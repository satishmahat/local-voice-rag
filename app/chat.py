"""Command-line chat loop for testing text questions."""

from __future__ import annotations

import argparse
import sys
import time

from app.config import load_settings
from app.llm import LlmError
from app.qa import Conversation
from app.query_log import log_answer


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def print_sources(result_sources: list) -> None:
    if not result_sources:
        return
    print("Sources:")
    seen: set[str] = set()
    for chunk in result_sources:
        if chunk.source in seen:
            continue
        seen.add(chunk.source)
        print(f"  - {chunk.title}: {chunk.source} (score {chunk.score:.3f})")


def ask_once(conversation: Conversation, question: str, show_sources: bool) -> None:
    print("Assistant: ", end="", flush=True)
    streamed: list[str] = []
    started = time.perf_counter()

    def on_token(piece: str) -> None:
        streamed.append(piece)
        print(piece, end="", flush=True)

    result = conversation.ask(question, on_token=on_token)
    print()
    if "".join(streamed).strip() != result.answer:
        print(f"Assistant: {result.answer}")
    if show_sources:
        print_sources(result.sources)
        print(f"Best score: {result.best_score:.3f}")
    log_answer(
        conversation.settings,
        result,
        question=question,
        channel="chat",
        latency={"total_seconds": round(time.perf_counter() - started, 3)},
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask the local company assistant text questions.")
    parser.add_argument("--question", action="append", default=[], help="Ask one question and exit. Repeat for a follow-up.")
    parser.add_argument("--hide-sources", action="store_true", help="Do not print retrieved sources.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_stdout()
    args = parse_args(argv)
    settings = load_settings()
    conversation = Conversation(settings)
    show_sources = not args.hide_sources

    if args.question:
        try:
            for question in args.question:
                print(f"You: {question}")
                ask_once(conversation, question, show_sources)
                print()
        except LlmError as exc:
            print(f"Assistant error: {exc}")
            return 1
        except FileNotFoundError as exc:
            print(str(exc))
            return 1
        return 0

    print(f"{settings.company.name} assistant. Type a question, or /reset, /quit.")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"/quit", "/exit", "quit", "exit"}:
            break
        if question.lower() == "/reset":
            conversation.reset()
            print("Conversation memory cleared.")
            continue
        try:
            ask_once(conversation, question, show_sources)
        except LlmError as exc:
            print(f"Assistant error: {exc}")
        except FileNotFoundError as exc:
            print(str(exc))
            return 1
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
