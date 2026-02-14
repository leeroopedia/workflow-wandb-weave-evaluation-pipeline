# Weave Evaluation Pipeline

> Systematically evaluate LLM applications using W&B Weave's Dataset, Scorer, and Evaluation framework with tracked, reproducible results.

## Overview

### What is this?

A ready-to-use pipeline for evaluating LLM-powered applications. It takes a set of test examples, runs them through your model, scores the outputs against expected results, and produces aggregated quality metrics -- all tracked and versioned through Weights & Biases Weave.

### Why use this?

Manually testing LLM outputs is slow and inconsistent. This pipeline automates the evaluation process so you can measure quality across hundreds of examples with multiple scoring criteria in a single run. Every evaluation is logged to Weave, making it straightforward to compare model versions, track regressions, and share results with your team.

### When to use this?

Use this pipeline when you need to:

- **Compare model versions** -- swap in a new model or prompt and see how metrics change
- **Validate prompt changes** -- quantify the impact of prompt engineering decisions
- **Benchmark against a baseline** -- establish and track quality thresholds
- **Set up continuous evaluation** -- integrate into CI/CD to catch regressions before deployment

**Example use cases:**
- Evaluating a QA chatbot's answer accuracy across a curated test set
- Scoring summarization quality with multiple metrics (similarity, keyword coverage)
- Comparing GPT-4 vs. Claude outputs on the same evaluation dataset
- Running nightly evaluations to detect performance drift

---

## Quick Start

### Prerequisites

- Python 3.10+
- A [Weights & Biases](https://wandb.ai) account (free tier works)
- `WANDB_API_KEY` environment variable set

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-wandb-weave-evaluation-pipeline.git
cd workflow-wandb-weave-evaluation-pipeline
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the example evaluation
python scripts/run_evaluation.py --project my-eval-project

# Quick functional-style evaluation
python scripts/quick_eval.py --project my-eval-project
```

---

## Project Structure

```
workflow-wandb-weave-evaluation-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default evaluation configuration
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py            # Dataset creation and management
│   ├── models/
│   │   ├── __init__.py
│   │   └── base.py               # Model base class and examples
│   ├── scorers/
│   │   ├── __init__.py
│   │   ├── exact_match.py        # Exact match scorer
│   │   ├── similarity.py         # Levenshtein similarity scorer
│   │   └── function_scorer.py    # Function-based scorer examples
│   └── evaluation/
│       ├── __init__.py
│       └── runner.py             # Evaluation orchestration
├── scripts/
│   ├── run_evaluation.py         # Main entry point (class-based)
│   └── quick_eval.py             # Minimal entry point (function-based)
└── examples/
    ├── custom_scorer_example.py  # Custom scorer with column_map
    └── pandas_dataset_example.py # Creating datasets from DataFrames
```

**Why this structure?** The repository follows an evaluation/benchmarking convention where the core concerns are separated:
- **data/** -- dataset preparation from various sources (lists, pandas, HuggingFace)
- **models/** -- model definitions that encapsulate inference logic
- **scorers/** -- independent scoring functions that measure different quality dimensions
- **evaluation/** -- orchestration that ties datasets, models, and scorers together

This separation makes it easy to swap any component: use a different dataset, plug in a new model, or add scorers without changing the rest of the pipeline.

---

## Configuration

The `config/default.yaml` file contains default settings. You can also pass parameters via CLI flags.

### Key Parameters

| Parameter | CLI Flag | Description | Default |
|-----------|----------|-------------|---------|
| Project name | `--project` | W&B Weave project identifier | `weave-evaluation-demo` |
| Trials | `--trials` | Number of evaluation trials per example | `1` |
| Model name | `--model-name` | Identifier for the model | `echo` |
| Dataset name | `--dataset-name` | Name for the evaluation dataset | `qa-examples` |
| Publish dataset | `--publish-dataset` | Publish dataset to Weave for versioning | `false` |

### Environment Variables

| Variable | Description |
|----------|-------------|
| `WANDB_API_KEY` | W&B authentication key (required) |
| `WEAVE_PARALLELISM` | Number of parallel evaluation workers (default: 10) |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare a Dataset

```python
from src.data.dataset import create_dataset_from_list

dataset = create_dataset_from_list(
    rows=[
        {"question": "What is 2+2?", "expected": "4"},
        {"question": "Capital of France?", "expected": "Paris"},
    ],
    name="my-eval-set",
)
```

Datasets can also be created from pandas DataFrames or HuggingFace datasets:

```python
from src.data.dataset import create_dataset

# From pandas
ds = create_dataset(df, source_type="pandas", name="from-pandas")

# From HuggingFace
ds = create_dataset(hf_dataset, source_type="huggingface", name="from-hf")
```

#### 2. Define a Model

Subclass `weave.Model` and implement a `predict` method:

```python
import weave
from weave import Model

class MyLLMModel(Model):
    model_name: str = "gpt-4"
    system_prompt: str = "You are a helpful assistant."

    @weave.op
    async def predict(self, question: str) -> dict:
        # Your LLM call here
        response = await call_llm(self.model_name, question)
        return {"generated_text": response}
```

Or use a simple `@weave.op` function:

```python
@weave.op
def my_model(question: str) -> dict:
    return {"generated_text": call_llm(question)}
```

#### 3. Define Scorers

**Class-based scorer** (supports `column_map` and custom `summarize`):

```python
from weave import Scorer

class MyScorer(Scorer):
    @weave.op
    def score(self, *, output, expected: str) -> dict:
        return {"correct": output["generated_text"] == expected}
```

**Function-based scorer** (simpler for quick experiments):

```python
@weave.op
def my_scorer(*, output, expected: str) -> dict:
    return {"correct": output["generated_text"] == expected}
```

#### 4. Run the Evaluation

```python
from src.evaluation.runner import run_evaluation

results = run_evaluation(
    dataset=dataset,
    model=model,
    scorers=[MyScorer(), my_scorer],
    trials=1,
)
```

#### 5. Analyze Results

Results are returned as a dict with per-scorer summary statistics:

```python
# Example output:
{
    "MyScorer": {"correct": {"true_count": 3, "true_fraction": 0.75}},
    "my_scorer": {"correct": {"true_count": 4, "true_fraction": 1.0}},
    "model_latency": {"mean": 0.523}
}
```

View detailed per-example results in the [Weave UI](https://wandb.ai) under your project.

### Built-in Scorers

| Scorer | Description | Output |
|--------|-------------|--------|
| `ExactMatchScorer` | Case-insensitive exact comparison | `{"match": bool}` |
| `LevenshteinSimilarityScorer` | Fuzzy similarity score (0-1) | `{"similarity": float, "passed": bool}` |
| `contains_keyword_scorer` | Substring containment check | `{"contains": bool}` |

---

## Development

### Running Tests

```bash
pytest tests/
```

### Code Style

This project uses standard Python conventions:
- Type hints on all function signatures
- Docstrings with Args/Returns/Examples format
- `logging` module for output (not print statements)

---

## References

- [W&B Weave Documentation](https://wandb.me/weave)
- [Weave Evaluation Guide](https://weave-docs.wandb.ai/guides/core-types/evaluations)
- [Weave GitHub Repository](https://github.com/wandb/weave)
- [Weave Scorers Reference](https://weave-docs.wandb.ai/guides/evaluation/scorers)

---

## License

MIT
