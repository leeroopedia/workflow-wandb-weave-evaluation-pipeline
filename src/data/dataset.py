"""Dataset preparation utilities for Weave evaluations.

Provides helper functions to create and manage Weave Datasets from various
sources including Python lists, pandas DataFrames, and HuggingFace datasets.
Datasets are versioned and immutable once published to Weave.

Reference: weave/dataset/dataset.py (Dataset class)
"""

import logging
from typing import Any

import weave
from weave import Dataset

logger = logging.getLogger(__name__)


def create_dataset_from_list(
    rows: list[dict[str, Any]],
    name: str | None = None,
    description: str | None = None,
    publish: bool = False,
) -> Dataset:
    """Create a Weave Dataset from a list of dictionaries.

    Each dictionary represents one evaluation example. Keys should include
    both input fields (passed to the model) and expected output fields
    (used by scorers for comparison).

    Args:
        rows: List of dicts, each representing one evaluation example.
        name: Optional name for the dataset (used when publishing).
        description: Optional description of the dataset contents.
        publish: If True, publish the dataset to Weave for versioning.

    Returns:
        A Weave Dataset instance.

    Raises:
        ValueError: If rows is empty or contains empty dicts.

    Examples:
        >>> dataset = create_dataset_from_list(
        ...     rows=[
        ...         {"question": "What is 2+2?", "expected": "4"},
        ...         {"question": "Capital of France?", "expected": "Paris"},
        ...     ],
        ...     name="math-and-geography",
        ... )
    """
    if not rows:
        raise ValueError("Cannot create a dataset with an empty list of rows.")

    kwargs: dict[str, Any] = {"rows": rows}
    if name:
        kwargs["name"] = name
    if description:
        kwargs["description"] = description

    dataset = Dataset(**kwargs)
    logger.info(
        "Created dataset '%s' with %d rows and columns: %s",
        name or "(unnamed)",
        len(rows),
        list(rows[0].keys()),
    )

    if publish:
        ref = weave.publish(dataset, name=name)
        logger.info("Published dataset: %s", ref.uri())

    return dataset


def create_dataset(
    source: Any,
    name: str | None = None,
    description: str | None = None,
    source_type: str = "list",
    publish: bool = False,
) -> Dataset:
    """Create a Weave Dataset from various source formats.

    Supports creating datasets from Python lists, pandas DataFrames,
    and HuggingFace datasets.

    Args:
        source: The data source. Type depends on source_type.
        name: Optional name for the dataset.
        description: Optional description.
        source_type: One of "list", "pandas", "huggingface".
        publish: If True, publish the dataset to Weave.

    Returns:
        A Weave Dataset instance.

    Raises:
        ValueError: If source_type is not recognized.

    Examples:
        >>> # From a list
        >>> ds = create_dataset([{"q": "hi", "a": "hello"}], source_type="list")

        >>> # From a pandas DataFrame
        >>> import pandas as pd
        >>> df = pd.DataFrame({"q": ["hi"], "a": ["hello"]})
        >>> ds = create_dataset(df, source_type="pandas")
    """
    if source_type == "list":
        return create_dataset_from_list(
            rows=source, name=name, description=description, publish=publish
        )
    elif source_type == "pandas":
        dataset = Dataset.from_pandas(source)
        if name:
            dataset.name = name
        if description:
            dataset.description = description
        if publish:
            weave.publish(dataset, name=name)
        return dataset
    elif source_type == "huggingface":
        dataset = Dataset.from_hf(source)
        if name:
            dataset.name = name
        if description:
            dataset.description = description
        if publish:
            weave.publish(dataset, name=name)
        return dataset
    else:
        raise ValueError(
            f"Unknown source_type '{source_type}'. Use 'list', 'pandas', or 'huggingface'."
        )
