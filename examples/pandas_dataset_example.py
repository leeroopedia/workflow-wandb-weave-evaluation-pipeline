#!/usr/bin/env python3
"""Example: Creating a Weave Dataset from a pandas DataFrame.

Shows how to convert a pandas DataFrame into a Weave Dataset
for use in evaluations.
"""

import asyncio
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import weave
from weave import Dataset, Evaluation


@weave.op
def simple_model(question: str) -> dict[str, str]:
    """A simple model that returns a fixed response."""
    return {"generated_text": f"Response to: {question}"}


@weave.op
def length_scorer(*, output: Any) -> dict[str, Any]:
    """Score based on output length."""
    if isinstance(output, dict):
        text = str(output.get("generated_text", ""))
    else:
        text = str(output)
    return {"length": len(text), "non_empty": len(text) > 0}


def main() -> None:
    try:
        import pandas as pd
    except ImportError:
        print("This example requires pandas. Install with: pip install pandas")
        return

    weave.init("pandas-dataset-example")

    # Create a DataFrame
    df = pd.DataFrame(
        {
            "question": [
                "What is Python?",
                "What is machine learning?",
                "What is an API?",
            ],
            "expected": [
                "A programming language",
                "A subset of AI",
                "Application Programming Interface",
            ],
        }
    )

    # Convert to Weave Dataset
    dataset = Dataset.from_pandas(df)
    dataset.name = "programming-qa"

    evaluation = Evaluation(dataset=dataset, scorers=[length_scorer])
    results = asyncio.run(evaluation.evaluate(simple_model))

    print("Pandas Dataset Evaluation Results:")
    print(results)

    weave.finish()


if __name__ == "__main__":
    main()
