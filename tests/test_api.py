"""Integration tests for the FastAPI benchmark control plane endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "rag-vs-ml-bench"
    assert body["dataset_documents"] == 360
    assert body["eval_queries"] == 60


def test_root_serves_dark_mode_fallback_dashboard(api_client: TestClient) -> None:
    resp = api_client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "rag-vs-ml-bench" in resp.text
    assert "Run 60-Query Benchmark" in resp.text


def test_run_benchmark_and_fetch_results(api_client: TestClient) -> None:
    run_resp = api_client.post("/api/benchmarks/run", json={"top_k": 3, "max_queries": 18})
    assert run_resp.status_code == 200
    body = run_resp.json()
    run_id = body["run_id"]
    assert body["eval_query_count"] == 18
    assert len(body["comparisons"]) == 18
    assert body["classical"]["cost_per_1k_usd"] < body["rag"]["cost_per_1k_usd"]

    list_resp = api_client.get("/api/benchmarks")
    assert list_resp.status_code == 200
    assert list_resp.json()["count"] == 1

    detail_resp = api_client.get(f"/api/benchmarks/{run_id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["run_id"] == run_id
    assert len(detail_resp.json()["comparisons"]) == 18


def test_get_benchmark_unknown_id_returns_404(api_client: TestClient) -> None:
    resp = api_client.get("/api/benchmarks/bench_missing")
    assert resp.status_code == 404


def test_live_single_query_compare_endpoint(api_client: TestClient) -> None:
    resp = api_client.post(
        "/api/query/compare",
        json={
            "query": "Kubernetes pods stuck in CrashLoopBackOff with exit code 137 OOMKilled",
            "top_k": 3,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["classical"]["predicted_category"] == "ci_deployments"
    assert body["rag"]["predicted_category"] == "ci_deployments"
    assert len(body["rag"]["retrieved_doc_ids"]) == 3
    assert body["rag"]["faithfulness"] > 0.8
    assert body["comparison"]["category_agreement"] is True
    assert body["comparison"]["cost_savings_ratio_classical"] > 100.0


def test_live_query_compare_rejects_short_query(api_client: TestClient) -> None:
    resp = api_client.post("/api/query/compare", json={"query": "hi"})
    assert resp.status_code == 422
