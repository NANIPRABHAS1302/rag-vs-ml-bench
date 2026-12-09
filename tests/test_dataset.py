"""Tests for deterministic benchmark dataset generation."""

from __future__ import annotations

from collections import Counter

from bench.dataset import CATEGORIES, BenchmarkDataset, build_benchmark_dataset


def test_dataset_size_and_category_balance(shared_dataset: BenchmarkDataset) -> None:
    assert len(shared_dataset.documents) == 360
    assert len(shared_dataset.eval_queries) == 60
    assert tuple(shared_dataset.categories) == CATEGORIES

    doc_counts = Counter(doc.category for doc in shared_dataset.documents)
    query_counts = Counter(q.expected_category for q in shared_dataset.eval_queries)
    for cat in CATEGORIES:
        assert doc_counts[cat] == 60
        assert query_counts[cat] == 10


def test_dataset_is_deterministic_for_same_seed() -> None:
    ds_a = build_benchmark_dataset(seed=42)
    ds_b = build_benchmark_dataset(seed=42)
    assert ds_a.model_dump() == ds_b.model_dump()


def test_eval_queries_reference_valid_same_category_documents(shared_dataset: BenchmarkDataset) -> None:
    docs_by_id = {doc.doc_id: doc for doc in shared_dataset.documents}
    for q in shared_dataset.eval_queries:
        assert len(q.expected_doc_ids) == 6
        for doc_id in q.expected_doc_ids:
            assert doc_id in docs_by_id
            assert docs_by_id[doc_id].category == q.expected_category


def test_eval_queries_cover_routing_and_synthesis_types(shared_dataset: BenchmarkDataset) -> None:
    types = Counter(q.query_type for q in shared_dataset.eval_queries)
    assert types["routing"] > 0
    assert types["synthesis"] > 0
