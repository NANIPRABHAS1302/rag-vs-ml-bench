"""Tests for the TF-IDF + LightGBM classical ML pipeline."""

from __future__ import annotations

import pytest

from bench.classical_pipeline import CLASSICAL_COST_PER_QUERY_USD, ClassicalMLPipeline
from bench.dataset import BenchmarkDataset


def test_predict_before_fit_raises_runtime_error() -> None:
    pipeline = ClassicalMLPipeline()
    with pytest.raises(RuntimeError, match="must be fitted"):
        pipeline.predict_one("Stripe webhook failed")


def test_classical_fit_reports_expected_metadata(shared_dataset: BenchmarkDataset) -> None:
    pipeline = ClassicalMLPipeline(random_state=42)
    meta = pipeline.fit(shared_dataset.documents)
    assert pipeline.is_fitted is True
    assert meta["num_documents"] == 360
    assert meta["num_classes"] == 6
    assert meta["vocab_size"] > 200
    assert meta["train_time_ms"] > 0.0


def test_classical_single_prediction_schema_and_probabilities(
    fitted_classical: ClassicalMLPipeline,
) -> None:
    pred = fitted_classical.predict_one(
        "PostgreSQL connection pool exhausted throwing FATAL too many clients errors"
    )
    assert pred.predicted_category == "database_storage"
    assert 0.0 < pred.confidence <= 1.0
    assert len(pred.top_3_probabilities) == 3
    assert pred.latency_ms >= 0.0
    assert pred.estimated_cost_usd == CLASSICAL_COST_PER_QUERY_USD
    assert "database_storage" in pred.template_response


def test_classical_generalizes_accurately_to_unseen_eval_queries(
    fitted_classical: ClassicalMLPipeline,
    shared_dataset: BenchmarkDataset,
) -> None:
    correct = sum(
        1
        for q in shared_dataset.eval_queries
        if fitted_classical.predict_one(q.query).predicted_category == q.expected_category
    )
    accuracy = correct / len(shared_dataset.eval_queries)
    assert accuracy >= 0.85
