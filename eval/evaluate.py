"""RAG evaluation harness (LLM-as-judge).

Metrics per question:
  - faithfulness:      is the answer supported by the retrieved context? (0-1)
  - answer_relevance:  does the answer actually address the question? (0-1)
  - context_relevance: were the retrieved chunks relevant to the question? (0-1)

This is deliberately dependency-light (no RAGAS) so it runs anywhere. Swap in
RAGAS later if you want more metrics; the interface is the same idea.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Dict, List

from src.llm import get_client
from src.rag import answer_question
from src.config import settings

from eval.metrics import hit_rate_at_k, mrr_at_k

JUDGE_SYSTEM = (
    "You are a strict evaluator for a question-answering system. "
    "Score the given dimension from 0.0 to 1.0. Respond with ONLY a number."
)


def _score(prompt: str) -> float:
    raw = get_client().chat(system=JUDGE_SYSTEM, user=prompt).text
    match = re.search(r"[01](?:\.\d+)?", raw)
    return float(match.group()) if match else 0.0


def judge_faithfulness(answer: str, context: str) -> float:
    return _score(
        f"Context:\n{context}\n\nAnswer:\n{answer}\n\n"
        "How well is the answer supported by the context (no hallucination)? "
        "1.0 = fully supported, 0.0 = contradicts or fabricates. Score:"
    )


def judge_answer_relevance(question: str, answer: str) -> float:
    return _score(
        f"Question: {question}\n\nAnswer: {answer}\n\n"
        "How well does the answer address the question? Score:"
    )


def judge_context_relevance(question: str, context: str) -> float:
    return _score(
        f"Question: {question}\n\nRetrieved context:\n{context}\n\n"
        "How relevant is the retrieved context to the question? Score:"
    )


def evaluate(dataset_path: str) -> Dict:
    data = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    rows: List[Dict] = []

    for item in data:
        question = item["question"]
        result = answer_question(question)
        context = "\n\n".join(c.text for c in result.contexts)
        sources = [c.source for c in result.contexts]

        row = {
            "question": question,
            "answer": result.answer,
            "faithfulness": judge_faithfulness(result.answer, context),
            "answer_relevance": judge_answer_relevance(question, result.answer),
            "context_relevance": judge_context_relevance(question, context),
            "sources": sources,
        }

        expected_source = item.get("expected_source")
        if expected_source:
            k = settings.top_k
            row["expected_source"] = expected_source
            row["hit_rate_at_k"] = hit_rate_at_k(sources, expected_source, k)
            row["mrr_at_k"] = mrr_at_k(sources, expected_source, k)

        rows.append(row)
        line = (
            f"Q: {question[:60]:<60} "
            f"faith={row['faithfulness']:.2f} "
            f"ans_rel={row['answer_relevance']:.2f} "
            f"ctx_rel={row['context_relevance']:.2f}"
        )
        if expected_source:
            line += f" hit@k={row['hit_rate_at_k']:.2f} mrr@k={row['mrr_at_k']:.2f}"
        print(line)

    summary = {
        "n": len(rows),
        "faithfulness": round(mean(r["faithfulness"] for r in rows), 3),
        "answer_relevance": round(mean(r["answer_relevance"] for r in rows), 3),
        "context_relevance": round(mean(r["context_relevance"] for r in rows), 3),
    }
    retrieval_rows = [r for r in rows if "hit_rate_at_k" in r]
    if retrieval_rows:
        summary["hit_rate_at_k"] = round(mean(r["hit_rate_at_k"] for r in retrieval_rows), 3)
        summary["mrr_at_k"] = round(mean(r["mrr_at_k"] for r in retrieval_rows), 3)
    print("\n=== Summary ===")
    for k, v in summary.items():
        print(f"{k:>18}: {v}")

    out_dir = Path("eval/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = out_dir / f"eval-{stamp}.json"
    out_path.write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8"
    )
    print(f"\nSaved detailed results to {out_path}")
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline.")
    parser.add_argument("--dataset", default="eval/dataset.json")
    args = parser.parse_args()
    evaluate(args.dataset)
