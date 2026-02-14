#!/usr/bin/env python3
"""Quick evaluation using Weave's functional API.

A minimal example showing how to run an evaluation using plain functions
instead of Model/Scorer classes. Useful for rapid prototyping.

Usage:
    python scripts/quick_eval.py --project my-weave-project
    python scripts/quick_eval.py --help
"""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import weave
from weave import Evaluation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# -- Define a simple model function --
@weave.op
def answer_question(question: str) -> dict[str, Any]:
    """A simple model function that returns a placeholder answer."""
    # Replace with your actual LLM call
    return {"generated_text": f"Answer to: {question}"}


# -- Define a simple scorer function --
@weave.op
def check_answer(*, output: Any, expected: str) -> dict[str, bool]:
    """Check if the expected answer appears in the model output."""
    if isinstance(output, dict):
        text = str(output.get("generated_text", ""))
    else:
        text = str(output)
    return {"contains_expected": expected.lower() in text.lower()}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--project",
        type=str,
        default="weave-quick-eval",
        help="Weave project name. Default: weave-quick-eval",
    )
    args = parser.parse_args()

    weave.init(args.project)

    examples = [
        {"question": "What is the capital of France?", "expected": "Paris"},
        {"question": "What is 2 + 2?", "expected": "4"},
        {"question": "Who painted the Mona Lisa?", "expected": "Leonardo da Vinci"},
    ]

    evaluation = Evaluation(
        dataset=examples,
        scorers=[check_answer],
    )

    logger.info("Running quick evaluation...")
    results = asyncio.run(evaluation.evaluate(answer_question))

    print("\n" + "=" * 50)
    print("QUICK EVAL RESULTS")
    print("=" * 50)
    print(json.dumps(results, indent=2, default=str))
    print("=" * 50)

    weave.finish()


if __name__ == "__main__":
    main()
