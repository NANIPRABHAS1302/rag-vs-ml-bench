"""Tests for the automated evaluator (faithfulness, Recall@3, latency, cost, verdict) and SQLite store."""

from __future__ import annotations

from pathlib import Path

from bench.classical_pipeline import ClassicalMLPipeline
from bench.dataset import BenchmarkDataset
from bench.evaluator import (
    BenchmarkEvaluator,
    compute_context_recall_at_k,
    compute_faithfulness,
    compute_reference_overlap,
)
from bench.rag_pipeline import ChromaRAGPipeline
from bench.store import BenchmarkStore


def test_compute_faithfulness_distinguishes_grounded_vs_hallucinated() -> None:
    contexts = [
        "Rotate STRIPE_WEBHOOK_SECRET in Vault and replay failed invoice webhook events."
    ]
    grounded = "Rotate STRIPE_WEBHOOK_SECRET in Vault and replay failed webhook events."
    hallucinated = "Reboot quantum flux capacitor inside lunar datacenter."

    assert compute_faithfulness(grounded, contexts) >= 0.9
    assert compute_faithfulness(hallucinated, contexts) == 0.0


def test_compute_context_recall_at_k() -> None:
    expected = ["DOC-001", "DOC-002", "DOC-003", "DOC-004"]
    assert compute_context_recall_at_k(["DOC-001", "DOC-002", "DOC-003"], expected, k=3) == 1.0
    assert compute_context_recall_at_k(["DOC-001", "DOC-099", "DOC-100"], expected, k=3) == round(1 / 3, 4)
    assert compute_context_recall_at_k(["DOC-099"], expected, k=3) == 0.0
    assert compute_context_recall_at_k(["DOC-001"], [], k=3) == 0.0


def test_compute_reference_overlap() -> None:
    ref = "Enable PRAGMA journal_mode=WAL and set busy_timeout=15000 on SQLite."
    strong = "Enable PRAGMA journal_mode=WAL and set busy_timeout=15000."
    weak = "Restart Kubernetes ingress controller."
    assert compute_reference_overlap(strong, ref) > 0.75
    assert compute_reference_overlap(weak, ref) == 0.0


def test_full_evaluator_produces_metrics_tradeoffs_and_verdict(
    fitted_classical: ClassicalMLPipeline,
    indexed_rag: ChromaRAGPipeline,
    shared_dataset: BenchmarkDataset,
) -> None:
    evaluator = BenchmarkEvaluator()
    result = evaluator.evaluate(
        fitted_classical,
        indexed_rag,
        shared_dataset.eval_queries,
        dataset_size=len(shared_dataset.documents),
        top_k=3,
    )

    assert result.eval_query_count == 60
    assert result.classical.accuracy >= 0.85
    assert result.classical.macro_f1 >= 0.85
    assert result.rag.context_recall_at_3 >= 0.75
    assert result.rag.faithfulness >= 0.90
    assert result.rag.cost_per_1k_usd > result.classical.cost_per_1k_usd
    assert result.tradeoffs.cost_savings_ratio > 100.0
    assert result.verdict.winner_routing == "Classical LightGBM"
    assert result.verdict.winner_synthesis == "ChromaDB RAG"
    assert len(result.comparisons) == 60


def test_sqlite_store_persists_and_reloads_benchmark_run(
    tmp_path: Path,
    fitted_classical: ClassicalMLPipeline,
    indexed_rag: ChromaRAGPipeline,
    shared_dataset: BenchmarkDataset,
) -> None:
    store = BenchmarkStore(tmp_path / "bench_store.db")
    evaluator = BenchmarkEvaluator()
    evaluation = evaluator.evaluate(
        fitted_classical,
        indexed_rag,
        shared_dataset.eval_queries[:12],
        dataset_size=len(shared_dataset.documents),
        top_k=3,
    )

    saved = store.save_evaluation(evaluation)
    assert saved.run_id.startswith("bench_")
    assert len(saved.comparisons) == 12

    listed = store.list_runs(limit=10)
    assert len(listed) == 1
    assert listed[0].run_id == saved.run_id

    reloaded = store.get_run(saved.run_id)
    assert reloaded is not None
    assert reloaded.classical == saved.classical
    assert reloaded.rag == saved.rag
    assert len(reloaded.comparisons) == 12


def test_sqlite_store_returns_none_for_missing_run(tmp_path: Path) -> None:
    store = BenchmarkStore(tmp_path / "empty_store.db")
    assert store.get_run("bench_doesnotexist") is None
