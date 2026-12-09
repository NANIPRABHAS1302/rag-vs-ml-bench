"""Tests for the offline ChromaDB Vector RAG pipeline."""

from __future__ import annotations

import pytest

from bench.dataset import BenchmarkDataset
from bench.rag_pipeline import ChromaRAGPipeline


def test_query_before_index_raises_runtime_error() -> None:
    rag = ChromaRAGPipeline(persist_dir=None, collection_name="unindexed_test")
    with pytest.raises(RuntimeError, match="must be indexed"):
        rag.query_one("Okta SAML SSO fails")


def test_chromadb_indexes_all_corpus_documents_offline(shared_dataset: BenchmarkDataset) -> None:
    rag = ChromaRAGPipeline(persist_dir=None, collection_name="index_verify_test")
    meta = rag.index_documents(shared_dataset.documents)
    assert rag.is_indexed is True
    assert rag.indexed_count == 360
    assert meta["indexed_documents"] == 360
    assert meta["index_time_ms"] > 0.0


def test_rag_retrieves_grounded_context_and_tracks_tokens_and_cost(
    indexed_rag: ChromaRAGPipeline,
) -> None:
    pred = indexed_rag.query_one(
        "Users cannot sign in through Okta SAML SSO because assertion signature validation fails.",
        top_k=3,
    )
    assert pred.predicted_category == "auth_security"
    assert len(pred.retrieved_doc_ids) == 3
    assert len(pred.retrieved_contexts) == 3
    assert pred.prompt_tokens > 30
    assert pred.completion_tokens > 5
    assert pred.estimated_cost_usd > 0.0
    assert pred.generator_mode == "extractive_local"
    assert len(pred.answer) > 20


def test_rag_achieves_strong_hit_rate_on_eval_queries(
    indexed_rag: ChromaRAGPipeline,
    shared_dataset: BenchmarkDataset,
) -> None:
    hits = 0
    for q in shared_dataset.eval_queries:
        pred = indexed_rag.query_one(q.query, top_k=3)
        if set(pred.retrieved_doc_ids) & set(q.expected_doc_ids):
            hits += 1
    assert (hits / len(shared_dataset.eval_queries)) >= 0.85
