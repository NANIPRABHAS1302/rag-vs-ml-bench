# `rag-vs-ml-bench` v1.0

An **Evaluated RAG & LLM-vs-Classical ML Benchmark Harness** built with **Python 3.12**, **FastAPI**, **LightGBM 4.7+**, **ChromaDB 1.5+**, **SQLite**, and **Next.js 15 (TypeScript + Tailwind + Recharts)** — measuring **accuracy, macro-F1, Context Recall@3, faithfulness, p50/p95 latency, and cost-per-1k-queries** to empirically prove when a classical ML model beats an LLM/RAG stack.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph UI["Dark-Mode Visualization Layer"]
        Next["Next.js 15 App Router<br/>TypeScript · Tailwind · Recharts"]
        Fallback["Standalone FastAPI Dashboard<br/>(GET /)"]
    end

    subgraph ControlPlane["FastAPI Benchmark Control Plane"]
        API["/api/benchmarks/run<br/>/api/benchmarks/{run_id}<br/>/api/query/compare"]
        Dataset["Deterministic Corpus<br/>360 Runbooks · 60 Eval Queries"]
        Eval["Automated Evaluator<br/>F1 · Recall@3 · Faithfulness<br/>p50/p95 · $/1k · Verdict"]
        SQLite[("SQLite Store<br/>benchmark_runs + query_comparisons")]
    end

    subgraph Pipelines["Competing Inference Pipelines"]
        ML["Classical ML Pipeline<br/>TF-IDF + LSA + Centroids → LightGBM"]
        RAG["ChromaDB Vector RAG<br/>Offline Hashed Embeddings → Top-3<br/>Extractive / OpenAI / Gemini Gen"]
    end

    Next --> API
    Fallback --> API
    Dataset --> ML
    Dataset --> RAG
    API --> Eval
    Eval --> ML
    Eval --> RAG
    Eval --> SQLite
```

---

## Sample Benchmark Results (360 Docs · 60 Unseen Eval Queries)

Measured offline on Python 3.12 (`lightgbm 4.7.0`, `chromadb 1.5.9`, `seed=42`, `top_k=3`):

| Metric | Classical ML (`TF-IDF + LSA + LightGBM`) | Vector RAG (`ChromaDB + Grounded Gen`) | Winner / Takeaway |
| --- | :---: | :---: | --- |
| **Classification Accuracy** | **96.7%** | 90.0% | **LightGBM (+6.7 pp)** |
| **Macro-F1** | **0.967** | 0.900 | **LightGBM (+0.067)** |
| **p50 Latency** | **1.47 ms** | 3.13 ms *(local)* | **LightGBM (2.1x faster)** |
| **p95 Latency** | **2.52 ms** | 4.64 ms *(local)* | **LightGBM (1.8x faster)** |
| **Cost / 1,000 Queries** | **\$0.0005** | \$0.2155 | **LightGBM (431x cheaper)** |
| **Context Recall@3 / Hit@3** | N/A | **82.2% / 86.7%** | **ChromaDB RAG** |
| **Grounded Faithfulness** | N/A | **100.0%** | **ChromaDB RAG** |
| **Synthesis Reference Overlap (F1)** | 5.5% *(static template)* | **61.7%** | **ChromaDB RAG (+56.1 pp)** |

> **Automated Recommendation Verdict:** *Use Classical LightGBM for high-volume ticket routing and classification (96.7% accuracy, 1.47ms p50, 431x cheaper per 1k queries); reserve ChromaDB RAG+LLM for open-ended remediation synthesis (61.7% grounded reference overlap vs. 5.5% for static templates). In production, combine both in a two-tier cascade where LightGBM classifies the queue in <2ms and filters ChromaDB metadata before RAG retrieval.*

---

## FastAPI Control Plane Endpoints

| Method & Path | Description |
| --- | --- |
| `GET /` | Standalone dark-mode obsidian-and-crimson benchmark dashboard (works even without Next.js running). |
| `GET /api/health` | Service status, dataset counts (`360` docs, `60` eval queries), categories, and readiness state. |
| `POST /api/benchmarks/run` | Executes Classical LightGBM vs. ChromaDB RAG across the eval suite and persists results in SQLite. |
| `GET /api/benchmarks` | Lists persisted benchmark runs with aggregate metrics and tradeoffs. |
| `GET /api/benchmarks/{run_id}` | Returns full run metrics, recommendation verdict, and all per-query diffs. |
| `POST /api/query/compare` | Live side-by-side playground running a single query through both LightGBM and ChromaDB RAG. |

---

## Quickstart

### 1. Backend Setup (Python 3.12)

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
pip install --no-deps -e .
```

Start the FastAPI control plane (includes standalone dark-mode dashboard at `http://127.0.0.1:8000/`):

```bash
uvicorn bench.api:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Next.js 15 Frontend Setup (Optional Rich Charts UI)

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:3000** (connects to `NEXT_PUBLIC_API_BASE_URL`, defaulting to `http://127.0.0.1:8000`) for interactive Recharts Accuracy/Latency/Cost charts and live side-by-side query comparisons.

### 3. Optional Live LLM Generation

Everything runs **100% offline** by default using deterministic local hashed embeddings (`LocalHashedEmbeddingFunction`) and grounded extractive synthesis. To enable live hosted LLM generation inside the RAG pipeline, set either `OPENAI_API_KEY` or `GEMINI_API_KEY` and instantiate `BenchmarkEngine(use_live_llm=True)`.

---

## Verification & Test Results

- **Backend `pytest -v`**: **`24 passed in 3.53s`** — **0 failed, 0 warnings**
  - `tests/test_dataset.py` — Determinism, 360-doc / 60-query balance, ground-truth evidence integrity.
  - `tests/test_classical_pipeline.py` — LightGBM training, feature pipeline, sub-2ms inference, >85% unseen generalization.
  - `tests/test_rag_pipeline.py` — Offline ChromaDB indexing, top-3 retrieval hit rate, token & cost tracking.
  - `tests/test_evaluator_and_store.py` — Faithfulness, Context Recall@3, Reference Overlap, automated Recommendation Verdict, SQLite persistence.
  - `tests/test_api.py` — All FastAPI endpoints (`/`, `/api/health`, `/api/benchmarks/run`, `/api/benchmarks`, `/api/benchmarks/{run_id}`, `/api/query/compare`).
- **Frontend `npm run build` (Next.js 15.5.29)**: Compiled cleanly with 0 TypeScript or build errors.
