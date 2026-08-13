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

```
                ┌─────────────┐     embed      ┌──────────────┐
  documents ──▶ │  ingest.py  │ ─────────────▶ │  Chroma      │
 (.md/.txt/.pdf)│  chunk+embed│                │  vector DB   │
                └─────────────┘                └──────┬───────┘
                                                      │ similarity search
  user question ──▶ Streamlit UI ──▶ FastAPI ──▶ retriever ──▶ LLM ──▶ answer
                                                                 + cited sources

  eval/evaluate.py ──▶ runs gold Q&A set ──▶ LLM-as-judge scores ──▶ eval/results/
```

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

Detailed JSON is written to `eval/results/` (gitignored). Extend `eval/dataset.json`
with your own gold questions, or swap the custom judge for RAGAS.

## Tests

```bash
pytest        # chunking tests run fully offline (no API key needed)
```

## What's intentionally kept out of git

Secrets and regenerable artifacts are gitignored so the repo is safe to publish:
`.env`, `chroma_db/`, private corpora, and eval result dumps. Anyone can clone,
copy `.env.example` to `.env`, add their own key, and reproduce the whole system.

## Security note

The API ships **without authentication** — fine for local/demo use. Before
deploying publicly, add an API-key header, OAuth, or put it behind a gateway,
otherwise anyone could spend your LLM credits.

## Project layout

```
src/         config, LLM wrapper, ingestion, retrieval, RAG core, FastAPI app
app/         Streamlit UI
eval/        gold dataset + LLM-as-judge evaluation harness
data/        sample documents (put your own corpora here)
tests/       offline unit tests
```
