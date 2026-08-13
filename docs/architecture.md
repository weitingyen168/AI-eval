# Architecture

This document describes how the RAG Q&A system is wired together: the offline
**ingestion** path that builds the vector store, the online **query** path that
answers questions with citations and metrics, and the **evaluation** harness
that scores quality offline.

```mermaid
flowchart TD
    subgraph Ingestion["Ingestion (offline)"]
        D["Documents<br/>(.md / .txt / .pdf)"] --> C["Chunk<br/>(src/ingest.py)"]
        C --> E["Embed<br/>(text-embedding-3-small)"]
        E --> V[("Chroma<br/>vector DB")]
    end

    subgraph Query["Query path (online)"]
        Q["User question"] --> API["FastAPI /query<br/>(src/api.py)"]
        API --> R["Retriever<br/>(src/retriever.py)"]
        R -->|similarity search| V
        V -->|top-k chunks| RAG["RAG core<br/>(src/rag.py)"]
        RAG --> LLM["LLM<br/>(src/llm.py)"]
        LLM --> RESP["Response:<br/>answer + citations + metrics"]
    end

    subgraph Eval["Evaluation harness (offline)"]
        DS["eval/dataset.json<br/>(+ expected_source)"] --> EV["eval/evaluate.py"]
        EV --> RAG
        EV --> J["LLM-as-judge<br/>faithfulness / relevance"]
        EV --> M["Retrieval metrics<br/>hit_rate@k / MRR@k<br/>(eval/metrics.py)"]
        J --> OUT["eval/results/*.json"]
        M --> OUT
    end

    UI["Streamlit UI<br/>(app/streamlit_app.py)"] --> API
```

## Components

**Ingestion (`src/ingest.py`)** — Loads documents from a data directory, splits
them into overlapping chunks, embeds each chunk with the configured embedding
model, and upserts the vectors plus source metadata into Chroma. Run once (or
whenever the corpus changes) before serving queries.

**Chroma vector DB** — Persistent local vector store holding chunk embeddings
and metadata. It backs similarity search for both the query path and the
evaluation harness. The `chromadb` import is lazy so the API and eval modules
can be imported without loading it.

**Retriever (`src/retriever.py`)** — Embeds the incoming question and performs a
top-k similarity search against Chroma, returning the most relevant chunks with
their source names and scores.

**RAG core (`src/rag.py`)** — Orchestrates a single answer. It times retrieval
and generation separately with `time.perf_counter`, builds a grounded prompt
from the retrieved chunks, calls the LLM, and assembles an `Answer` containing
the response text, cited contexts, and a `QueryMetrics` object (latencies,
token counts, and estimated cost). The no-context path returns zeroed metrics.

**LLM wrapper (`src/llm.py`)** — Provider-agnostic client (OpenAI by default).
`chat()` returns a `ChatResult` with the text plus token usage read from the
API response; `embed()` produces embeddings for ingestion and retrieval.

**Metrics (`src/metrics.py`)** — Defines the `QueryMetrics` dataclass, the
approximate `MODEL_PRICING` table, and `estimate_cost()` (returns `0.0` for
unknown models) used to attach cost and latency data to every answer.

**FastAPI service (`src/api.py`)** — Exposes `/health` and `/query`. It maps the
RAG `Answer` onto a typed `QueryResponse` (question, answer, contexts, metrics),
rounding latencies to 3 decimals and cost to 6. No authentication is configured;
add auth before any public deployment.

**Streamlit UI (`app/streamlit_app.py`)** — Thin client over the API that shows
the answer, cited sources, and a compact metrics panel (total latency, total
tokens, estimated cost).

**Evaluation harness (`eval/`)** — `evaluate.py` runs the gold dataset through
the live pipeline, uses an LLM-as-judge for faithfulness / answer relevance /
context relevance, and — when an entry declares an `expected_source` — computes
retrieval `hit_rate@k` and `MRR@k` via `eval/metrics.py`. Per-question and
averaged results are written to `eval/results/`.
