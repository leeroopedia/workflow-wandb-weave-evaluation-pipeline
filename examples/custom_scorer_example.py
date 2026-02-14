#!/usr/bin/env python3
"""Example: Creating a custom scorer for domain-specific evaluation.

This example shows how to create a custom Scorer subclass with
column_map support and custom summarization logic.
"""

import asyncio
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import weave
from weave import Evaluation, Model, Scorer


# -- Custom scorer with domain-specific logic --
class SentimentAccuracyScorer(Scorer):
    """Scores whether predicted sentiment matches the expected sentiment.

    Uses column_map to remap dataset column names to scorer argument names.
    """

    @weave.op
    def score(self, *, output: Any, expected_sentiment: str) -> dict[str, Any]:
        if isinstance(output, dict):
            predicted = output.get("sentiment", "").lower()
        else:
            predicted = str(output).lower()

        expected = expected_sentiment.lower()
        correct = predicted == expected
        return {
            "correct": correct,
            "predicted": predicted,
            "expected": expected,
        }


# -- Model that classifies sentiment --
class SentimentModel(Model):
    """A mock sentiment analysis model."""

    model_name: str = "sentiment-v1"

    @weave.op
    async def predict(self, text: str) -> dict[str, str]:
        # Replace with actual sentiment classification logic
        text_lower = text.lower()
        if any(word in text_lower for word in ["great", "love", "excellent", "good"]):
            sentiment = "positive"
        elif any(word in text_lower for word in ["bad", "hate", "terrible", "awful"]):
            sentiment = "negative"
        else:
            sentiment = "neutral"
        return {"sentiment": sentiment}


def main() -> None:
    weave.init("sentiment-eval-example")

    dataset = [
        {"text": "I love this product, it's excellent!", "label": "positive"},
        {"text": "This is terrible, I hate it.", "label": "negative"},
        {"text": "The weather is okay today.", "label": "neutral"},
        {"text": "Great service and friendly staff!", "label": "positive"},
        {"text": "Awful experience, never again.", "label": "negative"},
    ]

    model = SentimentModel()

    # Use column_map to map 'expected_sentiment' (scorer arg) to 'label' (dataset column)
    scorer = SentimentAccuracyScorer(
        name="sentiment_accuracy",
        column_map={"expected_sentiment": "label"},
    )

    evaluation = Evaluation(dataset=dataset, scorers=[scorer])
    results = asyncio.run(evaluation.evaluate(model))

    print("Sentiment Evaluation Results:")
    print(results)

    weave.finish()


if __name__ == "__main__":
    main()
