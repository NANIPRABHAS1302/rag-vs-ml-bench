# rag-vs-ml-bench

**Empirically prove when a classical ML model beats a Vector RAG/LLM stack — controlled benchmark harness measuring accuracy, macro-F1, Context Recall@3, grounded faithfulness, p50/p95 latency, and cost-per-1k queries.**

[![CI](https://github.com/NANIPRABHAS1302/rag-vs-ml-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/NANIPRABHAS1302/rag-vs-ml-bench/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/NANIPRABHAS1302/rag-vs-ml-bench?color=E11D48&label=release)](https://github.com/NANIPRABHAS1302/rag-vs-ml-bench/releases/tag/v1.0.0)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![LightGBM vs ChromaDB](https://img.shields.io/badge/Benchmark-LightGBM%20vs%20ChromaDB%20RAG-E11D48)](#results--benchmarks)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Live Dashboard Preview

*Playwright capture of the standalone FastAPI obsidian-and-crimson benchmark control plane (`http://127.0.0.1:8000/`) immediately after executing a seeded evaluation run (`seed = 42`).*

![rag-vs-ml-bench Live Benchmark Dashboard](docs/media/dashboard-preview.png)

---

## Architecture

```mermaid
flowchart LR
    subgraph UI["Visualization Layer"]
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

## Results &amp; Benchmarks

Measured offline on Python 3.12 (`lightgbm 4.7.0`, `chromadb 1.5.9`, `seed = 42`, `top_k = 3`, `360` operational runbooks, `60` unseen evaluation queries). Verified by `pytest -v` (**`24 passed in 2.98s`**) and `next build` (0 TypeScript errors).

| Metric | Classical ML (`TF-IDF + LSA + LightGBM`) | Vector RAG (`ChromaDB + Grounded Gen`) | Winner / Measured Delta |
| :--- | :---: | :---: | :--- |
| **Classification Accuracy** | **`96.7%`** | `90.0%` | **LightGBM (`+6.7 pp`)** |
| **Macro-F1** | **`0.967`** | `0.900` | **LightGBM (`+0.067`)** |
| **p50 Latency** | **`1.47 ms`** | `3.13 ms` *(local)* | **LightGBM (`2.1x` faster)** |
| **p95 Latency** | **`2.52 ms`** | `4.64 ms` *(local)* | **LightGBM (`1.8x` faster)** |
| **Cost / 1,000 Queries** | **`$0.0005`** | `$0.2155` | **LightGBM (`431x` cheaper)** |
| **Context Recall@3 / Hit@3** | N/A | **`82.2% / 86.7%`** | **ChromaDB RAG** |
| **Grounded Faithfulness** | N/A | **`100.0%`** | **ChromaDB RAG** |
| **Synthesis Reference Overlap (F1)** | `5.5%` *(static template)* | **`61.7%`** | **ChromaDB RAG (`+56.1 pp`)** |

> **Production Takeaway:** Use Classical LightGBM for high-volume ticket routing/classification (`96.7%` accuracy, `1.47 ms` p50, `431x` lower cost per 1k queries); reserve ChromaDB RAG + LLM synthesis for open-ended remediation generation (`61.7%` reference F1 vs. `5.5%` static template). In production, combine both in a two-tier cascade where LightGBM classifies the queue in `<2 ms` and pre-filters ChromaDB metadata.

---

## Quick Start (3 Commands)

```bash
# 1. Create virtual environment & install backend dependencies
python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install --no-deps -e .

# 2. Launch FastAPI control plane & standalone dark-mode dashboard (100% offline default)
uvicorn bench.api:app --host 127.0.0.1 --port 8000

# 3. Verify all 24 backend tests (or run via Docker: docker compose up --build)
pytest -v
```

Optional Next.js 15 Recharts UI: `cd frontend && npm install && npm run dev` (`http://localhost:3000`, targeting `NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000`).

---

## Design Decisions &amp; Trade-offs

- **Deterministic Local Hashed Embeddings (`LocalHashedEmbeddingFunction`) as Default:** Enables 100% offline, zero-cost, reproducible CI execution across `pytest` and Docker without external API keys or downloading multi-hundred-MB embedding weights. *Trade-off:* Slightly lower semantic recall than dense neural embeddings on paraphrased queries; live OpenAI/Gemini synthesis can be toggled via `use_live_llm=True` and `.env`.
- **Dual UI Architecture (Embedded FastAPI HTML + Optional Next.js 15 Frontend):** Serving a zero-build standalone dark-mode dashboard at `GET /` guarantees anyone running `uvicorn` or `docker compose up` gets immediate visual benchmarks, while `frontend/` offers richer interactive Recharts charts. *Trade-off:* Two UI surfaces to keep aligned on API response schemas.
- **SQLite Persistence (`benchmark_runs` + `query_comparisons`) Over Ephemeral Memory:** Persists full per-query diffs and verdicts in a single zero-config file for regression comparison across runs. *Trade-off:* Single-writer concurrency suitable for local/benchmark workloads rather than multi-tenant production traffic.
- **TF-IDF + TruncatedSVD LSA + Class Centroids Before LightGBM:** Compresses sparse lexical features into dense semantic + centroid-distance signals so tree splits generalize cleanly on `360` documents without overfitting. *Trade-off:* Requires refitting vectorizers when new ticket categories are introduced.

---

## Limitations &amp; Future Work

- **Corpus Scale:** The deterministic corpus (`360` runbooks / `60` unseen queries) is intentionally fast for CI (`<3s` full suite); enterprise deployments with 100k+ docs should benchmark HNSW index recall/latency curves.
- **Live LLM Latency Variance:** Reported RAG latency (`3.13 ms` p50) reflects local retrieval + extractive synthesis; hosted LLM generation adds 300–1,500 ms network/token latency, widening LightGBM's speed advantage further.
- **Future Work:** Add BGE/E5 dense embedding toggle, implement the automated two-tier LightGBM → metadata-filtered ChromaDB cascade pipeline directly in `/api/benchmarks/run`, and export CSV/Parquet evaluation reports.

---

## Documentation &amp; License

- **Model Card:** [docs/MODEL_CARD.md](docs/MODEL_CARD.md)
- **Environment Template:** [.env.example](.env.example)
- **License:** Released under the [MIT License](LICENSE).
