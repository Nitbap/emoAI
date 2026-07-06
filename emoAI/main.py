#!/usr/bin/env python3
"""
main.py — CLI entry point for emoAI.

Usage:
    python main.py                          Interactive mode
    python main.py -v                       Interactive mode, verbose pipeline trace
    python main.py -m "message"             One-shot mode
    python main.py -m "message" -v          One-shot mode, verbose
"""

import argparse
import json
import sys

from orchestrator import EmoAIOrchestrator


def print_trace(trace: dict):
    print("\n" + "=" * 60)
    print("PIPELINE TRACE")
    print("=" * 60)
    for step_name, step_data in trace.items():
        print(f"\n--- Step {step_name} ---")
        if isinstance(step_data, (dict, list)):
            print(json.dumps(step_data, ensure_ascii=False, indent=2))
        else:
            print(step_data)
    print("=" * 60 + "\n")


def run_one_shot(orchestrator: EmoAIOrchestrator, message: str, verbose: bool):
    result = orchestrator.run(message, verbose=verbose)
    if verbose and "trace" in result:
        print_trace(result["trace"])
    print(result["final_response"])


def run_interactive(orchestrator: EmoAIOrchestrator, verbose: bool):
    print("emoAI — Emotion-Aware Multi-Agent Response System")
    print("Type your message in Bengali, English, or mixed language.")
    print("Type 'exit' or 'quit' to leave.\n")

    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not message:
            continue
        if message.lower() in ("exit", "quit"):
            print("Goodbye.")
            break

        try:
            result = orchestrator.run(message, verbose=verbose)
        except Exception as exc:  # noqa: BLE001 - keep the session alive on a bad turn
            print(f"[error] {exc}\n", file=sys.stderr)
            continue

        if verbose and "trace" in result:
            print_trace(result["trace"])
        print(f"emoAI: {result['final_response']}\n")


def main():
    parser = argparse.ArgumentParser(
        description="emoAI — Emotion-Aware Multi-Agent Response System"
    )
    parser.add_argument(
        "-m", "--message", type=str, default=None,
        help="Run in one-shot mode with this message instead of interactive mode",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Show the full pipeline trace for each turn",
    )
    args = parser.parse_args()

    try:
        orchestrator = EmoAIOrchestrator(memory_path="memory.json")
    except EnvironmentError as exc:
        print(f"Setup error: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.message:
        run_one_shot(orchestrator, args.message, args.verbose)
    else:
        run_interactive(orchestrator, args.verbose)


if __name__ == "__main__":
    main()
