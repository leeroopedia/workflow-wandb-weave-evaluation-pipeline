"""Similarity-based scorer using Levenshtein distance.

Provides a fuzzy matching scorer useful for evaluating LLM outputs
where exact matches are too strict. The score is normalized to [0, 1]
where 1.0 indicates an exact match.

Reference: weave/flow/scorer.py (Scorer base class)
"""

from typing import Any

import weave
from weave import Scorer


def _levenshtein_distance(s1: str, s2: str) -> int:
    """Compute the Levenshtein (edit) distance between two strings.

    Args:
        s1: First string.
        s2: Second string.

    Returns:
        The minimum number of single-character edits needed to
        transform s1 into s2.
    """
    if len(s1) < len(s2):
        return _levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


class LevenshteinSimilarityScorer(Scorer):
    """Scores model output using normalized Levenshtein similarity.

    The similarity score is computed as:
        1.0 - (edit_distance / max_length)

    This gives a score in [0, 1] where 1.0 means exact match.

    Attributes:
        threshold: Minimum similarity to consider a "pass". Default 0.8.

    Examples:
        >>> scorer = LevenshteinSimilarityScorer(threshold=0.7)
    """

    threshold: float = 0.8

    @weave.op
    def score(self, *, output: Any, expected: str) -> dict[str, Any]:
        """Compute similarity between model output and expected answer.

        Args:
            output: Model output dict with 'generated_text' key, or a string.
            expected: The expected correct answer.

        Returns:
            A dict with 'similarity' (float), 'passed' (bool), and
            'edit_distance' (int).
        """
        if isinstance(output, dict):
            model_answer = str(output.get("generated_text", ""))
        else:
            model_answer = str(output)

        expected_answer = str(expected)
        distance = _levenshtein_distance(
            model_answer.lower().strip(),
            expected_answer.lower().strip(),
        )
        max_len = max(len(model_answer), len(expected_answer), 1)
        similarity = 1.0 - (distance / max_len)

        return {
            "similarity": round(similarity, 4),
            "passed": similarity >= self.threshold,
            "edit_distance": distance,
        }
