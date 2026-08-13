"""Unit tests for src.metrics (offline, no API key)."""
from __future__ import annotations

from src.metrics import MODEL_PRICING, QueryMetrics, estimate_cost


def test_estimate_cost_known_model_arithmetic():
    # gpt-4o-mini: input 0.00015/1k, output 0.0006/1k
    # 1000 prompt -> 1.0 * 0.00015 = 0.00015
    # 500 completion -> 0.5 * 0.0006 = 0.0003
    # total = 0.00045
    cost = estimate_cost("gpt-4o-mini", 1000, 500)
    assert cost > 0.0
    assert cost == 0.00015 + 0.0003
    assert round(cost, 6) == 0.00045


def test_estimate_cost_matches_pricing_table():
    input_per_1k, output_per_1k = MODEL_PRICING["gpt-4o"]
    expected = (2000 / 1000.0) * input_per_1k + (1000 / 1000.0) * output_per_1k
    assert estimate_cost("gpt-4o", 2000, 1000) == expected


def test_estimate_cost_unknown_model_is_zero():
    assert estimate_cost("nonexistent-model", 1000, 500) == 0.0


def test_query_metrics_construction():
    m = QueryMetrics(
        retrieval_ms=1.5,
        generation_ms=2.5,
        total_ms=4.0,
        prompt_tokens=1000,
        completion_tokens=500,
        total_tokens=1500,
        estimated_cost_usd=0.00045,
    )
    assert m.retrieval_ms == 1.5
    assert m.generation_ms == 2.5
    assert m.total_ms == 4.0
    assert m.prompt_tokens == 1000
    assert m.completion_tokens == 500
    assert m.total_tokens == 1500
    assert m.estimated_cost_usd == 0.00045
