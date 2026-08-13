"""Render RAG evaluation results into a PNG for the README.

Reads the latest ``eval/results/*.json`` produced by ``python -m eval.evaluate``
and plots the summary metrics (all on a 0-1 scale). Requires matplotlib
(see requirements-dev.txt); it is NOT needed to run the app or the eval harness.

    python -m analysis.plot_results
    python -m analysis.plot_results --results eval/results/eval-YYYYMMDD-HHMMSS.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
OUT_PATH = PROJECT_ROOT / "assets" / "eval_metrics.png"

# Order + labels for the metrics we may find in the summary.
METRICS = [
    ("faithfulness", "Faithfulness"),
    ("answer_relevance", "Answer\nrelevance"),
    ("context_relevance", "Context\nrelevance"),
    ("hit_rate_at_k", "Hit rate@k"),
    ("mrr_at_k", "MRR@k"),
]
COLORS = ["#4c78a8", "#54a24b", "#72b7b2", "#e45756", "#f58518"]


def _latest_results() -> Path:
    files = sorted(RESULTS_DIR.glob("*.json"))
    if not files:
        raise SystemExit(
            "No eval results found. Run `python -m eval.evaluate` first "
            f"(expected a JSON file under {RESULTS_DIR})."
        )
    return files[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot RAG evaluation summary metrics.")
    parser.add_argument("--results", default=None, help="Path to an eval results JSON.")
    args = parser.parse_args()

    results_path = Path(args.results) if args.results else _latest_results()
    data = json.loads(results_path.read_text(encoding="utf-8"))
    summary = data.get("summary", {})
    n = summary.get("n", "?")

    labels, values, colors = [], [], []
    for i, (key, label) in enumerate(METRICS):
        if key in summary and summary[key] is not None:
            labels.append(label)
            values.append(float(summary[key]))
            colors.append(COLORS[i])

    if not values:
        raise SystemExit(f"No known metrics found in {results_path}.")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(labels, values, color=colors)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score (0-1)")
    ax.set_title(f"RAG evaluation — {n} questions")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}",
                ha="center", va="bottom", fontsize=10)

    fig.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=130)
    print(f"Wrote {OUT_PATH} from {results_path}")


if __name__ == "__main__":
    main()
