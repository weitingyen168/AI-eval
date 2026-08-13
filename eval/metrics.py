"""Retrieval quality metrics (hit rate and MRR) for evaluation."""
from __future__ import annotations

from typing import List


def hit_rate_at_k(retrieved_sources: List[str], expected: str, k: int) -> float:
    """Return 1.0 if `expected` matches any of the top-k retrieved sources.

    A match is a case-sensitive substring match: `expected` is contained in a
    retrieved source name. Returns 0.0 if there is no match in the top-k.
    """
    for source in retrieved_sources[:k]:
        if expected in source:
            return 1.0
    return 0.0


def mrr_at_k(retrieved_sources: List[str], expected: str, k: int) -> float:
    """Return the reciprocal rank of the first matching source in the top-k.

    The reciprocal rank is 1 / rank where rank is the 1-based position of the
    first retrieved source containing `expected`. Returns 0.0 if no match is
    found within the top-k results.
    """
    for rank, source in enumerate(retrieved_sources[:k], start=1):
        if expected in source:
            return 1.0 / rank
    return 0.0
