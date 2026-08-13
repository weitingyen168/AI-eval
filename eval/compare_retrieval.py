"""Compare retrieval strategies (vector vs keyword vs hybrid) on the eval set.

Retrieval-only: this makes NO LLM calls (only embeddings for the vector query),
so it is a cheap, fast way to show that hybrid retrieval improves hit_rate@k /
MRR@k over plain vector search. Requires documents to be ingested first.

Usage:
    python -m eval.compare_retrieval --dataset eval/dataset.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import List

from src.config import settings
from src.retriever import search
from eval.metrics import hit_rate_at_k, mrr_at_k

MODES = ["vector", "keyword", "hybrid"]


def compare(dataset_path: str) -> dict:
    data = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    scored = [item for item in data if item.get("expected_source")]
    if not scored:
        raise SystemExit("Dataset has no items with 'expected_source'; nothing to score.")

    k = settings.top_k
    summary = {}
    for mode in MODES:
        hits: List[float] = []
        mrrs: List[float] = []
        for item in scored:
            sources = [c.source for c in search(item["question"], top_k=k, mode=mode)]
            expected = item["expected_source"]
            hits.append(hit_rate_at_k(sources, expected, k))
            mrrs.append(mrr_at_k(sources, expected, k))
        summary[mode] = {
            "hit_rate_at_k": round(mean(hits), 3),
            "mrr_at_k": round(mean(mrrs), 3),
        }

    print(f"Retrieval comparison over {len(scored)} questions (k={k}):\n")
    print(f"{'mode':<10}{'hit_rate@k':>12}{'mrr@k':>10}")
    for mode in MODES:
        s = summary[mode]
        print(f"{mode:<10}{s['hit_rate_at_k']:>12}{s['mrr_at_k']:>10}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare retrieval strategies.")
    parser.add_argument("--dataset", default="eval/dataset.json")
    args = parser.parse_args()
    compare(args.dataset)
