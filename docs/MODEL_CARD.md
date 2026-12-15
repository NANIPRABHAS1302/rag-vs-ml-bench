# Model Card: `rag-vs-ml-bench` Classical LightGBM vs. ChromaDB Vector RAG Harness

## 1. Model & Benchmark Details
- **System:** `rag-vs-ml-bench` (`v1.0.0`) — Controlled side-by-side benchmark comparing a Classical ML routing pipeline (`TF-IDF + TruncatedSVD LSA + class centroids → LightGBM 4.7+`) against a Vector RAG pipeline (`ChromaDB 1.5+` with deterministic offline hashed embeddings + Top-3 retrieval + grounded extractive / optional LLM synthesis).
- **Owner:** Pyadhindi Lakshmi Narasimha Reddy (`NANIPRABHAS1302`)
- **License:** MIT

## 2. Intended Use & Out-of-Scope Uses
- **Intended Use:** Empirically guiding production architecture trade-offs between low-latency, low-cost classical ML classification and higher-cost grounded RAG synthesis, and demonstrating two-tier ML→RAG cascading.
- **Out-of-Scope Uses:** Treating synthetic runbook benchmark numbers as universal claims across arbitrary enterprise domains without re-running the harness on target corpora.

## 3. Dataset
- **Deterministic Runbook Corpus (`src/bench/dataset.py`):** `360` operational runbook documents and `60` unseen evaluation queries (`seed = 42`, `top_k = 3`) with ground-truth category labels and supporting evidence document IDs.

## 4. Verified Benchmark Results (`seed = 42`, `top_k = 3`)
Source: Offline evaluation on Python 3.12 (`lightgbm 4.7.0`, `chromadb 1.5.9`) and `pytest -v` (`24 passed in 2.98s`).

| Metric | Classical ML (`TF-IDF + LSA + LightGBM`) | Vector RAG (`ChromaDB + Grounded Gen`) | Measured Delta |
| :--- | :---: | :---: | :--- |
| Classification Accuracy | **`96.7%`** | `90.0%` | LightGBM `+6.7 pp` |
| Macro-F1 | **`0.967`** | `0.900` | LightGBM `+0.067` |
| p50 Latency | **`1.47 ms`** | `3.13 ms` *(local)* | LightGBM `2.1x` faster |
| p95 Latency | **`2.52 ms`** | `4.64 ms` *(local)* | LightGBM `1.8x` faster |
| Cost / 1,000 Queries | **`$0.0005`** | `$0.2155` | LightGBM `431x` cheaper |
| Context Recall@3 / Hit@3 | N/A | **`82.2% / 86.7%`** | ChromaDB RAG |
| Grounded Faithfulness | N/A | **`100.0%`** | ChromaDB RAG |
| Synthesis Reference Overlap (F1) | `5.5%` *(static template)* | **`61.7%`** | ChromaDB RAG `+56.1 pp` |

## 5. Limitations
- **Offline Embeddings Default:** Default local hashed embeddings ensure zero-cost deterministic CI reproducibility; dense neural embeddings (e.g., BGE/OpenAI) may raise Context Recall@3 at higher latency.
- **Corpus Scale:** `360` runbooks and `60` unseen queries validate routing/synthesis trade-offs cleanly in CI, but production deployments with 100k+ documents require HNSW index tuning and periodic retraining.
