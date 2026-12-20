"""Command-line chat with the research agent.

    uv run python cli.py --thread demo

State lives in research.db, so quitting and rerunning with the same --thread resumes the conversation.
Commands: /sources (list sources of this thread), /quit.
"""
import argparse
import os
import time

from ollama import ResponseError

from agent import DEFAULT_MODEL, format_source, new_turn, open_graph


def main():
    parser = argparse.ArgumentParser(description="Research Assistant Agent (LangGraph + Ollama)")
    parser.add_argument("--thread", default="default", help="conversation id; same id = same memory")
    args = parser.parse_args()

    graph = open_graph()
    config = {"configurable": {"thread_id": args.thread}}
    past = graph.get_state(config).values
    print(f"Thread '{args.thread}': {len(past.get('messages', []))} stored messages, "
          f"{len(past.get('sources', []))} sources. Type /quit to exit.")

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question in ("/quit", "/exit"):
            break
        if question == "/sources":
            for s in graph.get_state(config).values.get("sources", []):
                print(" ", format_source(s))
            continue
        if not question:
            continue
        start = time.perf_counter()
        try:
            for update in graph.stream(new_turn(question), config, stream_mode="updates"):
                for node, delta in update.items():
                    show(node, delta)
            print(f"\n({time.perf_counter() - start:.1f}s)")
        except (ConnectionError, ResponseError) as e:  # Ollama down or model missing: keep the session alive
            print(f"\n[error] Cannot get an answer from Ollama: {e}\n"
                  f"        Check `ollama serve` is running and `ollama pull {os.getenv('OLLAMA_MODEL', DEFAULT_MODEL)}` has been done.")


def show(node: str, delta: dict):
    """Print each graph step so tool calls are visible."""
    for m in delta.get("messages", []):
        if node == "agent" and m.tool_calls:
            for c in m.tool_calls:
                auto = " (auto: model skipped search)" if c["id"].startswith("auto-") else ""
                print(f"  [tool call] {c['name']}({c['args']}){auto}")
        elif node == "tools":
            heads = [line[:90] for line in m.content.splitlines() if line.startswith("[S")] or [m.content]
            print(f"  [tool result] {m.name}: " + "\n                ".join(heads))
        elif node == "finalize":
            print(f"\nAssistant: {m.content}")


if __name__ == "__main__":
    main()
