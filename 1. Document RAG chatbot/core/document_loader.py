import os
from typing import List, Tuple

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openrouter import ChatOpenRouter
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBEDDING_MODEL = "gemini-embedding-2-preview"
LLM_MODEL = "nvidia/nemotron-3.5-super-vl:free"

HYDE_PROMPT_TEMPLATE = """Please write a concise, plausible passage or hypothetical answer that directly addresses the following question.
Write it as if it were an excerpt from a relevant document. Do not mention that it is hypothetical.

Question: {question}
"""

RAG_PROMPT_TEMPLATE = """You are a helpful document assistant. Answer the following question based on the given document context.
If the answer is not present in the context, state that you could not find the answer in the uploaded document.

<context>
{context}
</context>

Question: {question}
"""


def load_and_split_pdf(
    file_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """Load a PDF file and split it into overlapping text chunks."""
    loader = PyPDFLoader(
        file_path=file_path,
        mode="single",
        pages_delimiter="",
    )
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return text_splitter.split_documents(docs)


def build_vectorstore(documents: List[Document]) -> FAISS:
    """Create a FAISS vector store from document chunks using Google Gemini embeddings."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY is not set in the environment.")

    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    return FAISS.from_documents(documents, embeddings)


def format_docs(docs: List[Document]) -> str:
    """Join retrieved document chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


def generate_hypothetical_answer(llm: ChatOpenRouter, question: str) -> str:
    """Generate a hypothetical answer (HyDE) to improve vector similarity retrieval."""
    hyde_prompt = ChatPromptTemplate.from_template(HYDE_PROMPT_TEMPLATE)
    hyde_chain = hyde_prompt | llm | StrOutputParser()
    return hyde_chain.invoke({"question": question})


def answer_question(vectorstore: FAISS, question: str, k: int = 3) -> Tuple[str, str, List[str]]:
    """Use HyDE to retrieve top-k relevant chunks and generate a grounded answer."""
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_api_key:
        raise ValueError("OPENROUTER_API_KEY is not set in the environment.")

    llm = ChatOpenRouter(model=LLM_MODEL, api_key=openrouter_api_key)

    # Step 1 (HyDE): Generate hypothetical/fake answer and use it for similarity search
    hypothetical_answer = generate_hypothetical_answer(llm, question)
    retrieved_docs = vectorstore.similarity_search(hypothetical_answer, k=k)

    # Step 2 (RAG): Generate actual answer grounded in the retrieved document chunks
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    chain = (
        {
            "context": lambda _: format_docs(retrieved_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    actual_answer = chain.invoke(question)
    sources = [doc.page_content for doc in retrieved_docs]
    return hypothetical_answer, actual_answer, sources
