#!/usr/bin/env python3
"""Run a Weave evaluation pipeline.

This is the main entry point for the evaluation workflow. It demonstrates
the full pipeline: dataset creation, model setup, scorer configuration,
evaluation execution, and result analysis.

Usage:
    python scripts/run_evaluation.py --project my-weave-project
    python scripts/run_evaluation.py --project my-weave-project --trials 3
    python scripts/run_evaluation.py --help

Environment:
    WANDB_API_KEY: Your Weights & Biases API key for authentication.
    WEAVE_PARALLELISM: Number of parallel workers (default: 10).
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import weave

from src.data.dataset import create_dataset_from_list
from src.evaluation.runner import run_evaluation
from src.models.base import ExampleModel
from src.scorers.exact_match import ExactMatchScorer
from src.scorers.function_scorer import contains_keyword_scorer
from src.scorers.similarity import LevenshteinSimilarityScorer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# -- Example evaluation dataset --
EXAMPLE_DATASET = [
    {
        "question": "What is the capital of France?",
        "expected": "Paris",
    },
    {
        "question": "Who wrote 'Romeo and Juliet'?",
        "expected": "William Shakespeare",
    },
    {
        "question": "What is the square root of 144?",
        "expected": "12",
    },
    {
        "question": "What planet is known as the Red Planet?",
        "expected": "Mars",
    },
    {
        "question": "In what year did World War II end?",
        "expected": "1945",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--project",
        type=str,
        default="weave-evaluation-demo",
        help="Weave project name (e.g., 'entity/project' or just 'project'). Default: weave-evaluation-demo",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Number of evaluation trials per example. Default: 1",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="echo",
        help="Model name identifier. Default: echo",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="qa-examples",
        help="Name for the evaluation dataset. Default: qa-examples",
    )
    parser.add_argument(
        "--publish-dataset",
        action="store_true",
        help="Publish the dataset to Weave for versioning.",
    )
    args = parser.parse_args()

    # Step 1: Initialize Weave
    logger.info("Initializing Weave project: %s", args.project)
    weave.init(args.project)

    # Step 2: Prepare the dataset
    logger.info("Creating evaluation dataset: %s", args.dataset_name)
    dataset = create_dataset_from_list(
        rows=EXAMPLE_DATASET,
        name=args.dataset_name,
        description="Example QA dataset for evaluation demonstration",
        publish=args.publish_dataset,
    )

    # Step 3: Define the model
    logger.info("Setting up model: %s", args.model_name)
    model = ExampleModel(
        model_name=args.model_name,
        prompt_template="Answer the following question concisely: {question}",
    )

    # Step 4: Configure scorers
    scorers = [
        ExactMatchScorer(name="exact_match", case_sensitive=False),
        LevenshteinSimilarityScorer(name="similarity", threshold=0.7),
        contains_keyword_scorer,
    ]
    logger.info("Configured %d scorers", len(scorers))

    # Step 5: Run the evaluation
    logger.info("Running evaluation with %d trials...", args.trials)
    results = run_evaluation(
        dataset=dataset,
        model=model,
        scorers=scorers,
        trials=args.trials,
    )

    # Step 6: Display results
    logger.info("Evaluation complete!")
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(json.dumps(results, indent=2, default=str))
    print("=" * 60)

    weave.finish()


if __name__ == "__main__":
    main()
