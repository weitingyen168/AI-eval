![CI](https://github.com/weitingyen168/AI-eval/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

# RAG Q&A System with Evaluation

A retrieval-augmented generation (RAG) service that answers questions grounded
in your own documents, with a **built-in evaluation harness** to measure answer
faithfulness, relevance, and retrieval quality.

> Why this repo stands out: most RAG demos stop at "it answers questions." This
> one adds an evaluation layer, source citations, a swappable LLM provider, an
> API + UI split, tests, and Docker — the things that separate a prototype from
> something production-minded.

## Prerequisites

- Python 3.11+
- **Your own LLM API key.** By default this uses OpenAI — set `OPENAI_API_KEY`
  in a `.env` file (see [Quick start](#quick-start-local)). The key is read from
  the environment and is never committed. Bring your own key from
  https://platform.openai.com/api-keys, or swap in another provider by editing
  `src/llm.py` and setting `LLM_PROVIDER`.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        D["Documents<br/>(.md/.txt/.pdf)"] --> C["Chunk + embed<br/>(ingest.py)"]
        C --> V[("Chroma<br/>vector DB")]
    end

    Q["User question"] --> UI["Streamlit UI"] --> API["FastAPI /query"]
    API --> R["Retriever"] -->|similarity search| V
    V -->|top-k chunks| RAG["RAG core"] --> LLM["LLM"]
    LLM --> RESP["Answer + citations + metrics"]

    EV["eval/evaluate.py"] --> RAG
    EV --> SCORE["LLM-as-judge +<br/>hit_rate@k / MRR@k"] --> OUT["eval/results/"]
```

See [docs/architecture.md](docs/architecture.md) for a full diagram and a
description of each component.

## Quick start (local)

```bash
# 1. Setup
python -m venv .venv
# Windows:  .venv\Scripts\activate    macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure secrets (never committed)
cp .env.example .env        # Windows: copy .env.example .env
#   then edit .env and add your OPENAI_API_KEY

# 3. Ingest the sample docs
python -m src.ingest --data-dir data/sample_docs

# 4. Run the API
uvicorn src.api:app --reload

# 5. In another terminal, run the UI
streamlit run app/streamlit_app.py
```

Ask a question at http://localhost:8501, or hit the API directly:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"What is retrieval-augmented generation?\"}"
```

### Response shape

Every `/query` response includes the answer, the cited source contexts, and a
`metrics` object with latency, token, and cost data:

```json
{
  "question": "What is retrieval-augmented generation?",
  "answer": "Retrieval-augmented generation (RAG) combines a retrieval step ...",
  "contexts": [
    { "source": "rag_overview.md", "score": 0.83, "text": "RAG combines ..." }
  ],
  "metrics": {
    "retrieval_ms": 42.117,
    "generation_ms": 812.334,
    "total_ms": 854.451,
    "prompt_tokens": 512,
    "completion_tokens": 96,
    "total_tokens": 608,
    "estimated_cost_usd": 0.000135
  }
}
```

Latencies are rounded to 3 decimals and cost to 6. Token counts come from the
LLM provider's usage report; `estimated_cost_usd` is derived from an approximate
per-model pricing table and is `0.0` for unrecognized models.

### Cost & performance

- `retrieval_ms` and `generation_ms` are timed separately (`time.perf_counter`),
  so you can see whether latency is dominated by vector search or the LLM call.
- `estimated_cost_usd` uses the approximate `MODEL_PRICING` table in
  `src/metrics.py`. Treat it as a rough guide, not a billing source of truth.
- The Streamlit UI surfaces total latency, total tokens, and estimated cost per
  answer so you can spot expensive or slow queries at a glance.

## Run with Docker

```bash
cp .env.example .env   # add your key first
docker compose up --build
# API on :8000, UI on :8501
# (ingest once inside the api container, or mount a pre-built chroma_db)
```

## Evaluation

```bash
python -m eval.evaluate --dataset eval/dataset.json
```

Outputs per-question and averaged scores for:
- **faithfulness** — is the answer supported by retrieved context (no hallucination)?
- **answer_relevance** — does the answer address the question?
- **context_relevance** — were the retrieved chunks relevant?

### Retrieval metrics

When a dataset entry includes an `expected_source` field, the harness also
reports two retrieval-quality metrics (with `k = settings.top_k`):

- **hit_rate@k** — `1.0` if the expected source appears in the top-k retrieved
  chunks, else `0.0`.
- **MRR@k** — the reciprocal rank (`1 / rank`) of the first matching source in
  the top-k, or `0.0` if none match.

Add `expected_source` to any gold question to opt in:

```json
{
  "question": "What is retrieval-augmented generation?",
  "ground_truth": "RAG combines retrieval with generation ...",
  "expected_source": "rag_overview.md"
}
```

Matching is a substring check against retrieved source names, so a filename like
`rag_overview.md` matches regardless of any path prefix. Per-question and
averaged `hit_rate_at_k` / `mrr_at_k` values are printed and saved alongside the
judge scores.

Detailed JSON is written to `eval/results/` (gitignored). Extend `eval/dataset.json`
with your own gold questions, or swap the custom judge for RAGAS.

### Visualize the results

Turn the latest results JSON into a metrics bar chart:

```bash
pip install -r requirements-dev.txt
python -m eval.evaluate                 # produces eval/results/*.json (needs your API key)
python -m analysis.plot_results         # writes assets/eval_metrics.png
```

The chart plots faithfulness, answer/context relevance, and the retrieval
metrics on a 0-1 scale — handy for a README screenshot once you've run a real
evaluation.

## Retrieval modes

Retrieval strategy is set with `RETRIEVAL_MODE` in `.env`:

- **`vector`** — dense semantic search over embeddings (Chroma).
- **`keyword`** — sparse BM25 lexical search (good for exact terms, IDs, rare words).
- **`hybrid`** (default) — runs both and fuses them with **Reciprocal Rank Fusion
  (RRF)**: `score(chunk) = Σ 1 / (RRF_K + rank)` across each ranked list. This
  combines vector recall with keyword precision without needing a reranker model.

`CANDIDATE_K` controls how many candidates each retriever contributes before fusion.

To show the payoff, compare strategies on your eval set — this makes **no LLM
calls**, so it's fast and free:

```bash
python -m eval.compare_retrieval --dataset eval/dataset.json
```

```
mode        hit_rate@k     mrr@k
vector           ...        ...
keyword          ...        ...
hybrid           ...        ...
```

## Tests

```bash
pytest        # runs fully offline (no API key needed)
```

Tests use a scripted fake LLM client and canned retrieval results (see
`tests/conftest.py`), so they never touch the network, an API key, or chromadb.
Coverage is reported for the `src` and `eval` packages via `pytest-cov`
(configured in `pytest.ini`); the retrieval/LLM library code is well covered,
while the live `eval/evaluate.py` and `eval/compare_retrieval.py` CLI harnesses
require a real API key and are run manually rather than in offline unit tests.

## What's intentionally kept out of git

Secrets and regenerable artifacts are gitignored so the repo is safe to publish:
`.env`, `chroma_db/`, private corpora, and eval result dumps. Anyone can clone,
copy `.env.example` to `.env`, add their own key, and reproduce the whole system.

## Security note

The API ships **without authentication** — fine for local/demo use. Before
deploying publicly, add an API-key header, OAuth, or put it behind a gateway,
otherwise anyone could spend your LLM credits.

## Roadmap

Future ideas, roughly in order of value:

- **Reranking** — a cross-encoder rerank step over the fused candidates to improve precision.
- **Multi-turn chat** — conversation history and follow-up question rewriting.
- **Streaming responses** — token-by-token streaming from the API and UI.
- **Authentication** — API-key/OAuth support so the service can be exposed safely.
- **Cloud deploy** — containerized deployment with a managed vector store.

> Done: hybrid retrieval (dense + BM25 fused with RRF) — see [Retrieval modes](#retrieval-modes).

## Project layout

```
src/         config, LLM wrapper, ingestion, retrieval, RAG core, FastAPI app
app/         Streamlit UI
eval/        gold dataset + LLM-as-judge evaluation harness
data/        sample documents (put your own corpora here)
tests/       offline unit tests
```
