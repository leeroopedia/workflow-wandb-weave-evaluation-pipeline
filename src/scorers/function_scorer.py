"""Function-based scorers for Weave evaluations.

Demonstrates how to use simple @weave.op-decorated functions as scorers
instead of Scorer subclasses. Function scorers are lightweight alternatives
when you don't need column_map or custom summarization.

Reference: weave/flow/scorer.py (function-based scorer pattern)
"""

from typing import Any

import weave


@weave.op
def contains_keyword_scorer(*, output: Any, expected: str) -> dict[str, Any]:
    """Check whether the model output contains the expected keyword.

    A lenient scorer that checks for substring containment rather
    than exact match. Useful for free-form text generation evaluation.

    Args:
        output: Model output dict with 'generated_text' key, or a string.
        expected: The keyword or phrase that should appear in the output.

    Returns:
        A dict with 'contains' (bool) indicating whether the expected
        text was found in the model output.

    Examples:
        >>> result = contains_keyword_scorer(
        ...     output={"generated_text": "The capital of France is Paris."},
        ...     expected="Paris",
        ... )
        >>> result["contains"]
        True
    """
    if isinstance(output, dict):
        model_answer = str(output.get("generated_text", ""))
    else:
        model_answer = str(output)

    return {"contains": expected.lower() in model_answer.lower()}
