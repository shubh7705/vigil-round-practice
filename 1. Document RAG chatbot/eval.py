import argparse
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openrouter import ChatOpenRouter

from core.document_loader import (
    LLM_MODEL,
    RAG_PROMPT_TEMPLATE,
    answer_question,
    build_vectorstore,
    format_docs,
    load_and_split_pdf,
)

DEFAULT_TEST_CASES: List[Dict[str, Optional[str]]] = [
    {
        "question": "Tell me about the technical projects.",
        "ground_truth": "Projects include WatchWise (movie discovery & social platform), CodeGraph AI (repository exploration with Tree-sitter and Qdrant), and a real-time AI backend platform with SSE streaming.",
    },
    {
        "question": "What technologies were used in CodeGraph AI?",
        "ground_truth": "FastAPI, React.js, Qdrant, Tree-sitter, Groq, and Python.",
    },
    {
        "question": "How was API latency improved in the real-time AI backend platform?",
        "ground_truth": "API latency was reduced by over 90%, from 2.5s to under 50ms.",
    },
    {
        "question": "What is the candidate's favorite color?",
        "ground_truth": "Not mentioned in the uploaded document; the assistant should state it could not find the answer.",
    },
]

JUDGE_PROMPT_TEMPLATE = """You are a strict RAG evaluation judge.
Score the RAG output from 1 (worst) to 5 (best) on each criterion below.

Criteria:
- context_relevance (1-5): How relevant are the retrieved sources to answering the question? (For unanswerable questions, score 5 if no false/misleading match is claimed, or 3 if neutral.)
- faithfulness (1-5): Is the actual answer strictly grounded in the retrieved sources without fabricating facts? (If the answer is not in the sources and the model says so, score 5.)
- answer_relevance (1-5): Does the actual answer directly and clearly address the question?
- correctness (1-5): How accurate is the actual answer compared to the ground truth?

Return ONLY valid JSON with integer keys:
{{"context_relevance": <int>, "faithfulness": <int>, "answer_relevance": <int>, "correctness": <int>, "reason": "<one short sentence>"}}

Question: {question}
Ground Truth: {ground_truth}
Retrieved Sources:
{sources}

Actual Answer:
{answer}
"""


def run_standard_rag(vectorstore: FAISS, question: str, k: int = 3) -> Tuple[str, List[str]]:
    """Run standard (non-HyDE) RAG using the raw question for similarity search."""
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_api_key:
        raise ValueError("OPENROUTER_API_KEY is not set in the environment.")

    retrieved_docs = vectorstore.similarity_search(question, k=k)
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    llm = ChatOpenRouter(model=LLM_MODEL, api_key=openrouter_api_key)

    chain = (
        {
            "context": lambda _: format_docs(retrieved_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    answer = chain.invoke(question)
    sources = [doc.page_content for doc in retrieved_docs]
    return answer, sources


def parse_judge_json(raw_text: str) -> Dict[str, Any]:
    """Extract JSON scores from the judge LLM response."""
    cleaned = raw_text.strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    try:
        data = json.loads(cleaned)
        return {
            "context_relevance": int(data.get("context_relevance", 0)),
            "faithfulness": int(data.get("faithfulness", 0)),
            "answer_relevance": int(data.get("answer_relevance", 0)),
            "correctness": int(data.get("correctness", 0)),
            "reason": str(data.get("reason", "")),
        }
    except (json.JSONDecodeError, ValueError, TypeError):
        return {
            "context_relevance": 0,
            "faithfulness": 0,
            "answer_relevance": 0,
            "correctness": 0,
            "reason": f"Failed to parse judge output: {raw_text[:120]}",
        }


def judge_response(
    llm: ChatOpenRouter,
    question: str,
    ground_truth: str,
    sources: List[str],
    answer: str,
) -> Dict[str, Any]:
    """Score a RAG response using LLM-as-a-Judge."""
    prompt = ChatPromptTemplate.from_template(JUDGE_PROMPT_TEMPLATE)
    chain = prompt | llm | StrOutputParser()
    joined_sources = "\n\n---\n\n".join(sources) if sources else "(none)"
    raw = chain.invoke(
        {
            "question": question,
            "ground_truth": ground_truth or "N/A",
            "sources": joined_sources,
            "answer": answer,
        }
    )
    return parse_judge_json(raw)


def load_test_cases(dataset_path: Optional[str]) -> List[Dict[str, Optional[str]]]:
    """Load evaluation cases from a JSON file or fall back to built-in defaults."""
    if not dataset_path:
        return DEFAULT_TEST_CASES
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Dataset JSON must be a list of {'question': ..., 'ground_truth': ...} objects.")
    return data


def summarize_results(records: List[Dict[str, Any]], mode_key: str) -> Dict[str, float]:
    """Compute average metrics for a given mode ('hyde' or 'standard')."""
    metrics = ["context_relevance", "faithfulness", "answer_relevance", "correctness", "latency_s"]
    summary: Dict[str, float] = {}
    if not records:
        return {m: 0.0 for m in metrics}

    for metric in metrics:
        if metric == "latency_s":
            values = [r[mode_key]["latency_s"] for r in records]
        else:
            values = [r[mode_key]["scores"][metric] for r in records]
        summary[metric] = round(sum(values) / len(values), 2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HyDE vs Standard RAG.")
    parser.add_argument("--pdf", default="resume.pdf", help="Path to the PDF file to index.")
    parser.add_argument("--dataset", default=None, help="Optional path to a JSON list of test cases.")
    parser.add_argument("--k", type=int, default=3, help="Number of chunks to retrieve.")
    parser.add_argument("--output", default="eval_results.json", help="Where to save detailed results JSON.")
    args = parser.parse_args()

    load_dotenv()
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_api_key:
        raise ValueError("OPENROUTER_API_KEY is not set in .env or environment.")

    print(f"Loading and indexing PDF: {args.pdf}")
    chunks = load_and_split_pdf(args.pdf)
    vectorstore = build_vectorstore(chunks)
    print(f"Indexed {len(chunks)} chunks.\n")

    test_cases = load_test_cases(args.dataset)
    judge_llm = ChatOpenRouter(model=LLM_MODEL, api_key=openrouter_api_key)

    results: List[Dict[str, Any]] = []
    for idx, case in enumerate(test_cases, start=1):
        question = case["question"]
        ground_truth = case.get("ground_truth") or ""
        print(f"[{idx}/{len(test_cases)}] Question: {question}")

        # 1. HyDE RAG
        t0 = time.perf_counter()
        hyde_fake, hyde_ans, hyde_sources = answer_question(vectorstore, question, k=args.k)
        hyde_latency = round(time.perf_counter() - t0, 2)
        hyde_scores = judge_response(judge_llm, question, ground_truth, hyde_sources, hyde_ans)

        # 2. Standard RAG
        t0 = time.perf_counter()
        std_ans, std_sources = run_standard_rag(vectorstore, question, k=args.k)
        std_latency = round(time.perf_counter() - t0, 2)
        std_scores = judge_response(judge_llm, question, ground_truth, std_sources, std_ans)

        print(
            f"  HyDE     -> latency={hyde_latency}s | ctx={hyde_scores['context_relevance']} "
            f"faith={hyde_scores['faithfulness']} rel={hyde_scores['answer_relevance']} corr={hyde_scores['correctness']}"
        )
        print(
            f"  Standard -> latency={std_latency}s | ctx={std_scores['context_relevance']} "
            f"faith={std_scores['faithfulness']} rel={std_scores['answer_relevance']} corr={std_scores['correctness']}\n"
        )

        results.append(
            {
                "question": question,
                "ground_truth": ground_truth,
                "hyde": {
                    "hypothetical_answer": hyde_fake,
                    "answer": hyde_ans,
                    "sources": hyde_sources,
                    "latency_s": hyde_latency,
                    "scores": hyde_scores,
                },
                "standard": {
                    "answer": std_ans,
                    "sources": std_sources,
                    "latency_s": std_latency,
                    "scores": std_scores,
                },
            }
        )

    hyde_summary = summarize_results(results, "hyde")
    std_summary = summarize_results(results, "standard")

    print("=== Evaluation Summary (Averages) ===")
    print(f"HyDE     : {hyde_summary}")
    print(f"Standard : {std_summary}")

    report = {
        "pdf": args.pdf,
        "k": args.k,
        "summary": {"hyde": hyde_summary, "standard": std_summary},
        "results": results,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved detailed report to {args.output}")


if __name__ == "__main__":
    main()
