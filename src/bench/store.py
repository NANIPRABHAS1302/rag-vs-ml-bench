"""SQLite persistence for benchmark runs and per-query Classical vs. RAG comparison logs."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from pydantic import BaseModel

from bench.evaluator import (
    BenchmarkEvaluation,
    ClassicalMetrics,
    QueryComparison,
    RagMetrics,
    RecommendationVerdict,
    TradeoffSummary,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class BenchmarkRunSummary(BaseModel):
    """Persisted benchmark run metadata and summary metrics."""

    run_id: str
    created_at: str
    dataset_size: int
    eval_query_count: int
    top_k: int
    classical: ClassicalMetrics
    rag: RagMetrics
    tradeoffs: TradeoffSummary
    verdict: RecommendationVerdict


class BenchmarkRunDetail(BenchmarkRunSummary):
    """Persisted benchmark run together with all per-query side-by-side comparisons."""

    comparisons: list[QueryComparison]


class BenchmarkStore:
    """Lazy-initialized SQLite store for benchmark evaluations and query diffs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        self._initialized = False

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA foreign_keys = ON;")
            if not self._initialized:
                self._apply_schema(conn)
                self._initialized = True
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _apply_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS benchmark_runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                dataset_size INTEGER NOT NULL,
                eval_query_count INTEGER NOT NULL,
                top_k INTEGER NOT NULL,
                classical_metrics_json TEXT NOT NULL,
                rag_metrics_json TEXT NOT NULL,
                tradeoffs_json TEXT NOT NULL,
                verdict_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS query_comparisons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL REFERENCES benchmark_runs(run_id) ON DELETE CASCADE,
                query_id TEXT NOT NULL,
                query_text TEXT NOT NULL,
                query_type TEXT NOT NULL,
                expected_category TEXT NOT NULL,
                classical_pred TEXT NOT NULL,
                classical_correct INTEGER NOT NULL,
                classical_confidence REAL NOT NULL,
                classical_latency_ms REAL NOT NULL,
                classical_answer_overlap REAL NOT NULL,
                rag_pred TEXT NOT NULL,
                rag_correct INTEGER NOT NULL,
                rag_recall_at_3 REAL NOT NULL,
                rag_faithfulness REAL NOT NULL,
                rag_answer_overlap REAL NOT NULL,
                rag_latency_ms REAL NOT NULL,
                rag_cost_usd REAL NOT NULL,
                rag_answer TEXT NOT NULL,
                retrieved_doc_ids_json TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_query_comparisons_run
            ON query_comparisons(run_id, id ASC);
            """
        )

    def save_evaluation(self, evaluation: BenchmarkEvaluation) -> BenchmarkRunDetail:
        """Persist a completed benchmark evaluation and all per-query diffs."""
        run_id = f"bench_{uuid.uuid4().hex[:12]}"
        created_at = _utc_now_iso()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO benchmark_runs (
                    run_id, created_at, dataset_size, eval_query_count, top_k,
                    classical_metrics_json, rag_metrics_json, tradeoffs_json, verdict_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    created_at,
                    evaluation.dataset_size,
                    evaluation.eval_query_count,
                    evaluation.top_k,
                    evaluation.classical.model_dump_json(),
                    evaluation.rag.model_dump_json(),
                    evaluation.tradeoffs.model_dump_json(),
                    evaluation.verdict.model_dump_json(),
                ),
            )

            conn.executemany(
                """
                INSERT INTO query_comparisons (
                    run_id, query_id, query_text, query_type, expected_category,
                    classical_pred, classical_correct, classical_confidence, classical_latency_ms,
                    classical_answer_overlap, rag_pred, rag_correct, rag_recall_at_3,
                    rag_faithfulness, rag_answer_overlap, rag_latency_ms, rag_cost_usd,
                    rag_answer, retrieved_doc_ids_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        c.query_id,
                        c.query_text,
                        c.query_type,
                        c.expected_category,
                        c.classical_pred,
                        1 if c.classical_correct else 0,
                        c.classical_confidence,
                        c.classical_latency_ms,
                        c.classical_answer_overlap,
                        c.rag_pred,
                        1 if c.rag_correct else 0,
                        c.rag_recall_at_3,
                        c.rag_faithfulness,
                        c.rag_answer_overlap,
                        c.rag_latency_ms,
                        c.rag_cost_usd,
                        c.rag_answer,
                        json.dumps(c.retrieved_doc_ids),
                    )
                    for c in evaluation.comparisons
                ],
            )

        return BenchmarkRunDetail(
            run_id=run_id,
            created_at=created_at,
            dataset_size=evaluation.dataset_size,
            eval_query_count=evaluation.eval_query_count,
            top_k=evaluation.top_k,
            classical=evaluation.classical,
            rag=evaluation.rag,
            tradeoffs=evaluation.tradeoffs,
            verdict=evaluation.verdict,
            comparisons=evaluation.comparisons,
        )

    def _row_to_summary(self, row: sqlite3.Row) -> BenchmarkRunSummary:
        return BenchmarkRunSummary(
            run_id=row["run_id"],
            created_at=row["created_at"],
            dataset_size=int(row["dataset_size"]),
            eval_query_count=int(row["eval_query_count"]),
            top_k=int(row["top_k"]),
            classical=ClassicalMetrics.model_validate_json(row["classical_metrics_json"]),
            rag=RagMetrics.model_validate_json(row["rag_metrics_json"]),
            tradeoffs=TradeoffSummary.model_validate_json(row["tradeoffs_json"]),
            verdict=RecommendationVerdict.model_validate_json(row["verdict_json"]),
        )

    def list_runs(self, limit: int = 30) -> list[BenchmarkRunSummary]:
        bounded = max(1, min(limit, 200))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM benchmark_runs ORDER BY created_at DESC LIMIT ?",
                (bounded,),
            ).fetchall()
        return [self._row_to_summary(row) for row in rows]

    def get_run(self, run_id: str) -> BenchmarkRunDetail | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM benchmark_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            comp_rows = conn.execute(
                "SELECT * FROM query_comparisons WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()

        summary = self._row_to_summary(row)
        comparisons = [
            QueryComparison(
                query_id=r["query_id"],
                query_text=r["query_text"],
                query_type=r["query_type"],
                expected_category=r["expected_category"],
                classical_pred=r["classical_pred"],
                classical_correct=bool(r["classical_correct"]),
                classical_confidence=float(r["classical_confidence"]),
                classical_latency_ms=float(r["classical_latency_ms"]),
                classical_answer_overlap=float(r["classical_answer_overlap"]),
                rag_pred=r["rag_pred"],
                rag_correct=bool(r["rag_correct"]),
                rag_recall_at_3=float(r["rag_recall_at_3"]),
                rag_faithfulness=float(r["rag_faithfulness"]),
                rag_answer_overlap=float(r["rag_answer_overlap"]),
                rag_latency_ms=float(r["rag_latency_ms"]),
                rag_cost_usd=float(r["rag_cost_usd"]),
                rag_answer=r["rag_answer"],
                retrieved_doc_ids=json.loads(r["retrieved_doc_ids_json"]),
            )
            for r in comp_rows
        ]
        return BenchmarkRunDetail(**summary.model_dump(), comparisons=comparisons)
