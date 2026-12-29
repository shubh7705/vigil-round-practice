import argparse
import logging

from agent import build_agent, run_agent

DEMO_QUERIES = [
    "Hello, how are you?",
    "Calculate 245 multiplied by 18.",
    "Is 192.0.2.10 suspicious?",
    "Check IP address 192.0.2.50.",
    "Identify suspicious login attempts.",
    "How can I prevent SQL injection?",
    "Check 192.0.2.10 and suggest prevention techniques.",
    "Check IP address 999.123.45.10.",
    "Divide 100 by zero.",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Cybersecurity Tool-Calling AI Agent")
    parser.add_argument("--query", "-q", type=str, help="Run a single query and exit.")
    parser.add_argument("--demo", action="store_true", help="Run all assignment test cases.")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable tool latency logging.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    try:
        agent_graph = build_agent()
    except Exception as exc:
        print(f"Failed to initialize agent: {exc}")
        return

    if args.query:
        result = run_agent(args.query, agent_graph=agent_graph)
        print(result.model_dump_json(indent=2))
        return

    if args.demo:
        for query in DEMO_QUERIES:
            print(f"\n>>> Query: {query}")
            result = run_agent(query, agent_graph=agent_graph)
            print(result.model_dump_json(indent=2))
        return

    print("Cybersecurity AI Assistant (type 'exit' or 'quit' to stop)")
    session_thread_id = "cli-session"
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        result = run_agent(user_input, agent_graph=agent_graph, thread_id=session_thread_id)
        print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
