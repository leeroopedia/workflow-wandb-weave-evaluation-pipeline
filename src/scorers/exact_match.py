"""Exact match scorer for comparing model output to expected values.

Implements a simple but common evaluation metric: whether the model's
output exactly matches the expected answer. Supports case-insensitive
matching and whitespace normalization.

Reference: weave/flow/scorer.py (Scorer base class)
"""

from typing import Any

import weave
from weave import Scorer


class ExactMatchScorer(Scorer):
    """Scores whether model output exactly matches the expected value.

    Attributes:
        case_sensitive: Whether comparison is case-sensitive. Default False.
        strip_whitespace: Whether to strip leading/trailing whitespace. Default True.

    Examples:
        >>> scorer = ExactMatchScorer(case_sensitive=False)
    """

    case_sensitive: bool = False
    strip_whitespace: bool = True

    @weave.op
    def score(self, *, output: Any, expected: str) -> dict[str, Any]:
        """Compare model output to the expected answer.

        Args:
            output: The model's output dictionary. Expected to have
                a 'generated_text' key, or be a string directly.
            expected: The expected correct answer.

        Returns:
            A dict with 'match' (bool) and 'details' about the comparison.
        """
        if isinstance(output, dict):
            model_answer = str(output.get("generated_text", ""))
        else:
            model_answer = str(output)

        expected_answer = str(expected)

        if self.strip_whitespace:
            model_answer = model_answer.strip()
            expected_answer = expected_answer.strip()

        if not self.case_sensitive:
            model_answer = model_answer.lower()
            expected_answer = expected_answer.lower()

        match = model_answer == expected_answer
        return {
            "match": match,
            "model_answer": model_answer,
            "expected_answer": expected_answer,
        }
