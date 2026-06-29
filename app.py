"""
app.py -- CLI entry point for the Dynamic Intent Detection System.

Usage
-----
python app.py                        # interactive REPL
python app.py --demo                 # run predefined demo
python app.py --query "buy macbook"  # single query
"""
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from detector import IntentDetector
from utils import get_logger

logger = get_logger(__name__)

# -----------------------------------------------------------------------
# Demo sentences
# -----------------------------------------------------------------------
DEMO_QUERIES = [
    "write a code of prime no in python",
    "book macbook for me",
    "good bye",
    "buya anthe lataptop forme",
    "Generate Rust code for binary search",
    "help me debug a Docker issue",
    "play meditation music",
    "Book tickets for Mumbai",
    "hi",
]

# -----------------------------------------------------------------------
# Output formatting
# -----------------------------------------------------------------------
def print_result(result: dict) -> None:
    sep = "=" * 52
    print("")
    print(sep)
    print("  Original  :", result["original_text"])
    print("  Corrected :", result["corrected_text"])
    print("  -- Components -----------------------------------------")
    if result.get("action"):
        print("  Action    :", result["action"])
    if result.get("technology"):
        print("  Technology:", result["technology"])
    if result.get("target"):
        print("  Target    :", result["target"])
    print("  -- Result ---------------------------------------------")
    print("  Intent    :", result["intent"])
    print("  Confidence:", str(int(result["confidence"] * 100)) + "%")
    print("  Embedding :", "shape=" + str(result["embedding_shape"]))
    print(sep)
    print("")

# -----------------------------------------------------------------------
# Modes
# -----------------------------------------------------------------------
def run_demo(detector: IntentDetector) -> None:
    print("")
    print("=" * 52)
    print("  DEMO -- Dynamic Intent Detection")
    print("=" * 52)
    for q in DEMO_QUERIES:
        print("")
        print("  User > " + q)
        print_result(detector.detect(q))


def run_interactive(detector: IntentDetector) -> None:
    print("")
    print("  Dynamic Intent Detection -- type 'exit' to quit")
    print("")
    while True:
        try:
            user_input = input("  User > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("")
            print("  Goodbye!")
            print("")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "bye", "q"):
            print("")
            print("  Goodbye!")
            print("")
            break

        print_result(detector.detect(user_input))


def run_single_query(detector: IntentDetector, query: str) -> None:
    print_result(detector.detect(query))

# -----------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="app.py",
        description="Dynamic Local Intent Detection (No External APIs)"
    )
    p.add_argument("--query", "-q", type=str, default=None, help="Single query")
    p.add_argument("--demo",  "-d", action="store_true",    help="Run demo")
    return p


def main() -> None:
    args = build_parser().parse_args()

    print("")
    print("  +==========================================+")
    print("  |   Dynamic Intent Detection Pipeline     |")
    print("  |   100% Local  *  No API Keys  *  FAST  |")
    print("  +==========================================+")
    print("")

    detector = IntentDetector()
    try:
        detector.build_or_load()
    except FileNotFoundError as exc:
        print("")
        print("[ERROR]", exc)
        print("  Place 'all-MiniLM-L6-v2' in the models/ folder.")
        print("")
        sys.exit(1)

    if args.query:
        run_single_query(detector, args.query)
    elif args.demo:
        run_demo(detector)
    else:
        run_interactive(detector)


if __name__ == "__main__":
    main()
