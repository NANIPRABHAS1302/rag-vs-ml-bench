"""Shared pytest fixtures for fast, deterministic offline benchmark tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bench.api import BenchmarkEngine, create_app
from bench.classical_pipeline import ClassicalMLPipeline
from bench.dataset import BenchmarkDataset, build_benchmark_dataset
from bench.rag_pipeline import ChromaRAGPipeline


@pytest.fixture(scope="session")
def shared_dataset() -> BenchmarkDataset:
    return build_benchmark_dataset(seed=42)


@pytest.fixture(scope="session")
def fitted_classical(shared_dataset: BenchmarkDataset) -> ClassicalMLPipeline:
    pipeline = ClassicalMLPipeline(random_state=42)
    pipeline.fit(shared_dataset.documents)
    return pipeline


@pytest.fixture(scope="session")
def indexed_rag(shared_dataset: BenchmarkDataset) -> ChromaRAGPipeline:
    pipeline = ChromaRAGPipeline(persist_dir=None, collection_name="test_runbooks_session", use_live_llm=False)
    pipeline.index_documents(shared_dataset.documents)
    return pipeline


@pytest.fixture()
def bench_engine(
    tmp_path: Path,
    shared_dataset: BenchmarkDataset,
    fitted_classical: ClassicalMLPipeline,
    indexed_rag: ChromaRAGPipeline,
) -> BenchmarkEngine:
    engine = BenchmarkEngine(db_path=tmp_path / "bench_test.db", seed=42)
    # Reuse session-fitted models for snappy API tests while isolating SQLite per test
    engine.dataset = shared_dataset
    engine.classical = fitted_classical
    engine.rag = indexed_rag
    engine._ready = True
    return engine


@pytest.fixture()
def api_client(bench_engine: BenchmarkEngine) -> TestClient:
    app = create_app(engine=bench_engine)
    return TestClient(app)
