"""
Interactive terminal chat with streaming responses.

Usage:
    python -m src.cli
    python -m src.cli --sources report.pdf,manual.pdf   # restrict to these files
"""

from __future__ import annotations

import argparse
import logging

from src.rag import RagEngine

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", type=str, default=None, help="Comma-separated filenames to restrict to")
    args = parser.parse_args()
    source_filter = [s.strip() for s in args.sources.split(",")] if args.sources else None

    engine = RagEngine()
    if source_filter:
        print(f"Restricting to: {', '.join(source_filter)}")
    else:
        print(f"Indexed documents: {', '.join(engine.available_sources) or '(none found)'}")

    history: list[tuple[str, str]] = []
    print("\nAsk questions about your indexed PDFs. Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        print("Assistant: ", end="", flush=True)
        full_text = []
        sources = []
        for chunk in engine.ask_stream(question, chat_history=history, sources=source_filter):
            if isinstance(chunk, str):
                print(chunk, end="", flush=True)
                full_text.append(chunk)
            else:
                sources = chunk
        print("\n")

        if sources:
            print("Sources:")
            for s in sources:
                page = f", p.{s.page}" if s.page else ""
                print(f"  - {s.file}{page}")
        print()

        history.append((question, "".join(full_text)))
        history = history[-5:]  # keep last few turns only


if __name__ == "__main__":
    main()
