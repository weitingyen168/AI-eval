"""Unit tests for eval.metrics (offline, no API key)."""
from __future__ import annotations

from eval.metrics import hit_rate_at_k, mrr_at_k


def test_hit_rate_hit_within_k():
    sources = ["a.md", "rag_overview.md", "c.md"]
    assert hit_rate_at_k(sources, "rag_overview.md", k=3) == 1.0


def test_hit_rate_miss_outside_k():
    sources = ["a.md", "b.md", "rag_overview.md"]
    # expected is at position 3, but k=2 excludes it
    assert hit_rate_at_k(sources, "rag_overview.md", k=2) == 0.0


def test_hit_rate_miss_not_present():
    sources = ["a.md", "b.md", "c.md"]
    assert hit_rate_at_k(sources, "rag_overview.md", k=3) == 0.0


def test_mrr_position_one():
    sources = ["rag_overview.md", "b.md", "c.md"]
    assert mrr_at_k(sources, "rag_overview.md", k=3) == 1.0


def test_mrr_position_two():
    sources = ["a.md", "rag_overview.md", "c.md"]
    assert mrr_at_k(sources, "rag_overview.md", k=3) == 0.5


def test_mrr_position_three():
    sources = ["a.md", "b.md", "rag_overview.md"]
    assert mrr_at_k(sources, "rag_overview.md", k=3) == 1.0 / 3.0


def test_mrr_miss_is_zero():
    sources = ["a.md", "b.md", "c.md"]
    assert mrr_at_k(sources, "rag_overview.md", k=3) == 0.0


def test_mrr_miss_outside_k_is_zero():
    sources = ["a.md", "b.md", "rag_overview.md"]
    assert mrr_at_k(sources, "rag_overview.md", k=2) == 0.0
