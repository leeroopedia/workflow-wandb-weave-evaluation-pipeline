"""Evaluation runner that orchestrates the full evaluation pipeline.

Ties together datasets, models, and scorers into a single evaluation run
using the Weave Evaluation framework. Handles both the declarative API
(Evaluation class) and provides utilities for result analysis.

Reference: weave/evaluation/eval.py (Evaluation class)
"""

import asyncio
import logging
from collections.abc import Callable
from typing import Any

import weave
from weave import Dataset, Evaluation, Model
from weave.flow.scorer import Scorer, auto_summarize

logger = logging.getLogger(__name__)


def run_evaluation(
    dataset: Dataset | list[dict[str, Any]],
    model: Any,
    scorers: list[Callable | Scorer] | None = None,
    preprocess_model_input: Callable[[dict], dict] | None = None,
    trials: int = 1,
    evaluation_name: str | None = None,
) -> dict[str, Any]:
    """Run a complete evaluation pipeline synchronously.

    This is the main entry point for running evaluations. It creates an
    Evaluation instance and executes it, returning aggregated results.

    Args:
        dataset: A Weave Dataset or list of dicts with evaluation examples.
        model: A Weave Model or @weave.op-decorated function to evaluate.
        scorers: List of scorers (Scorer subclasses or @weave.op functions).
        preprocess_model_input: Optional function to transform dataset rows
            before passing to the model.
        trials: Number of times to run each example (for variance analysis).
        evaluation_name: Optional display name for the evaluation run.

    Returns:
        A dict containing aggregated evaluation results with per-scorer
        summary statistics and model latency information.

    Examples:
        >>> import weave
        >>> weave.init("my-project")
        >>> results = run_evaluation(
        ...     dataset=[{"question": "What is 2+2?", "expected": "4"}],
        ...     model=my_model,
        ...     scorers=[ExactMatchScorer()],
        ... )
        >>> print(results)
    """
    eval_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "scorers": scorers,
        "trials": trials,
    }
    if preprocess_model_input is not None:
        eval_kwargs["preprocess_model_input"] = preprocess_model_input
    if evaluation_name is not None:
        eval_kwargs["evaluation_name"] = evaluation_name

    evaluation = Evaluation(**eval_kwargs)
    logger.info(
        "Starting evaluation with %d scorers and %d trials",
        len(scorers) if scorers else 0,
        trials,
    )

    results = asyncio.run(evaluation.evaluate(model))

    logger.info("Evaluation complete. Results: %s", results)
    return results


def summarize_results(score_rows: list[Any]) -> dict[str, Any] | None:
    """Summarize a list of score results using Weave's auto_summarize.

    Computes:
      - Mean and standard error for numeric scores
      - True count and true fraction for boolean scores
      - Recursive summarization for nested dicts

    Args:
        score_rows: List of individual score results from an evaluation run.

    Returns:
        A dict of summary statistics, or None if no summarizable data.

    Examples:
        >>> summarize_results([{"match": True}, {"match": False}, {"match": True}])
        {'true_count': 2, 'true_fraction': 0.6667}
    """
    return auto_summarize(score_rows)
