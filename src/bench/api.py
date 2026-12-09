"""FastAPI control plane exposing Classical LightGBM vs. ChromaDB RAG benchmarks and comparison playground."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from bench import __version__
from bench.classical_pipeline import ClassicalMLPipeline, ClassicalPrediction
from bench.dataset import BenchmarkDataset, build_benchmark_dataset
from bench.evaluator import BenchmarkEvaluator, compute_faithfulness
from bench.rag_pipeline import ChromaRAGPipeline, RagPrediction
from bench.store import BenchmarkRunDetail, BenchmarkStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"


class BenchmarkEngine:
    """Lazy-bootstrapped coordinator holding the corpus, trained LightGBM, indexed ChromaDB, and SQLite store."""

    def __init__(
        self,
        *,
        db_path: Path | None = None,
        seed: int = 42,
        use_live_llm: bool = False,
    ) -> None:
        self.seed = seed
        self.dataset: BenchmarkDataset = build_benchmark_dataset(seed=seed)
        self.classical = ClassicalMLPipeline(random_state=seed)
        self.rag = ChromaRAGPipeline(
            persist_dir=None,
            collection_name=f"incident_runbooks_{seed}",
            use_live_llm=use_live_llm,
        )
        self.evaluator = BenchmarkEvaluator()
        resolved_db = db_path or Path(os.getenv("BENCH_DB_PATH", str(Path.cwd() / "rag_vs_ml_bench.db")))
        self.store = BenchmarkStore(resolved_db)
        self._ready = False

    def ensure_ready(self) -> None:
        if not self._ready:
            self.classical.fit(self.dataset.documents)
            self.rag.index_documents(self.dataset.documents)
            self._ready = True

    def run_benchmark(self, *, top_k: int = 3, max_queries: int | None = None) -> BenchmarkRunDetail:
        self.ensure_ready()
        queries = self.dataset.eval_queries[:max_queries] if max_queries else self.dataset.eval_queries
        evaluation = self.evaluator.evaluate(
            self.classical,
            self.rag,
            queries,
            dataset_size=len(self.dataset.documents),
            top_k=top_k,
        )
        return self.store.save_evaluation(evaluation)

    def compare_query(self, query: str, *, top_k: int = 3) -> dict[str, Any]:
        self.ensure_ready()
        ml_pred: ClassicalPrediction = self.classical.predict_one(query)
        rag_pred: RagPrediction = self.rag.query_one(query, top_k=top_k)
        faithfulness = compute_faithfulness(rag_pred.answer, rag_pred.retrieved_contexts)
        speedup = round(rag_pred.latency_ms / max(ml_pred.latency_ms, 0.001), 2)
        cost_ratio = round(rag_pred.estimated_cost_usd / max(ml_pred.estimated_cost_usd, 1e-9), 2)

        return {
            "query": query,
            "top_k": top_k,
            "classical": ml_pred.model_dump(mode="json"),
            "rag": {
                **rag_pred.model_dump(mode="json"),
                "faithfulness": faithfulness,
            },
            "comparison": {
                "category_agreement": ml_pred.predicted_category == rag_pred.predicted_category,
                "latency_speedup_classical": speedup,
                "cost_savings_ratio_classical": cost_ratio,
            },
        }


class RunBenchmarkRequest(BaseModel):
    """Parameters for triggering a full Classical ML vs. RAG benchmark run."""

    top_k: int = Field(default=3, ge=1, le=10)
    max_queries: int | None = Field(default=None, ge=6, le=60)


class CompareQueryRequest(BaseModel):
    """Parameters for live side-by-side single-query comparison."""

    query: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)


def create_app(engine: BenchmarkEngine | None = None) -> FastAPI:
    """Create and configure the FastAPI control plane."""
    active_engine = engine or BenchmarkEngine()

    application = FastAPI(
        title="rag-vs-ml-bench Control Plane",
        version=__version__,
        description="Evaluated RAG & LLM-vs-Classical ML Benchmark Harness (LightGBM vs. ChromaDB RAG).",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.state.engine = active_engine

    @application.get("/", response_class=HTMLResponse)
    def serve_dashboard() -> HTMLResponse:
        """Serve the standalone obsidian-and-crimson benchmark dashboard."""
        if not INDEX_HTML_PATH.exists():
            raise HTTPException(status_code=500, detail="Dashboard HTML template not found.")
        return HTMLResponse(content=INDEX_HTML_PATH.read_text(encoding="utf-8"))

    @application.get("/api/health")
    def health_check() -> dict[str, Any]:
        """Return service status, corpus stats, and pipeline readiness."""
        return {
            "status": "ok",
            "service": "rag-vs-ml-bench",
            "version": __version__,
            "dataset_documents": len(active_engine.dataset.documents),
            "eval_queries": len(active_engine.dataset.eval_queries),
            "categories": active_engine.dataset.categories,
            "pipelines_ready": active_engine._ready,
        }

    @application.post("/api/benchmarks/run", response_model=BenchmarkRunDetail)
    def run_benchmark(payload: RunBenchmarkRequest | None = None) -> BenchmarkRunDetail:
        """Run LightGBM vs. ChromaDB RAG across the eval suite and persist results in SQLite."""
        req = payload or RunBenchmarkRequest()
        return active_engine.run_benchmark(top_k=req.top_k, max_queries=req.max_queries)

    @application.get("/api/benchmarks")
    def list_benchmarks(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
        """List saved benchmark runs with aggregate metrics and tradeoffs."""
        runs = active_engine.store.list_runs(limit=limit)
        return {
            "count": len(runs),
            "runs": [item.model_dump(mode="json") for item in runs],
        }

    @application.get("/api/benchmarks/{run_id}", response_model=BenchmarkRunDetail)
    def get_benchmark(run_id: str) -> BenchmarkRunDetail:
        """Fetch a single benchmark run including all per-query side-by-side diffs."""
        detail = active_engine.store.get_run(run_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Benchmark run '{run_id}' not found.")
        return detail

    @application.post("/api/query/compare")
    def compare_query(payload: CompareQueryRequest) -> dict[str, Any]:
        """Run a single query live through both Classical LightGBM and ChromaDB RAG side-by-side."""
        return active_engine.compare_query(payload.query, top_k=payload.top_k)

    return application


app = create_app()
