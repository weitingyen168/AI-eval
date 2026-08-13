"""Query performance + cost metrics for the RAG pipeline."""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterator, Tuple


@dataclass
class QueryMetrics:
    """Timing, token, and cost metrics for a single query."""

    retrieval_ms: float
    generation_ms: float
    total_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float


# Model -> (input_usd_per_1k_tokens, output_usd_per_1k_tokens).
# NOTE: These are approximate published prices and may change; treat as estimates.
MODEL_PRICING: Dict[str, Tuple[float, float]] = {
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4o": (0.0025, 0.01),
    # Embeddings have no separate "output" cost.
    "text-embedding-3-small": (0.00002, 0.0),
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate the USD cost of a call given token counts.

    Returns 0.0 if the model is unknown.
    """
    pricing = MODEL_PRICING.get(model)
    if pricing is None:
        return 0.0
    input_per_1k, output_per_1k = pricing
    return (prompt_tokens / 1000.0) * input_per_1k + (completion_tokens / 1000.0) * output_per_1k


@contextmanager
def perf_timer() -> Iterator[callable]:
    """Context manager yielding a callable that returns elapsed milliseconds.

    Usage::

        with perf_timer() as elapsed:
            do_work()
        ms = elapsed()
    """
    start = time.perf_counter()
    end: float | None = None

    def elapsed() -> float:
        stop = end if end is not None else time.perf_counter()
        return (stop - start) * 1000.0

    try:
        yield elapsed
    finally:
        end = time.perf_counter()
