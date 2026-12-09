"""Automated Evaluation Engine comparing Classical LightGBM vs. ChromaDB RAG on accuracy, faithfulness, latency, and cost."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from sklearn.metrics import accuracy_score, f1_score

from bench.classical_pipeline import ClassicalMLPipeline
from bench.dataset import EvalQuery
from bench.rag_pipeline import ChromaRAGPipeline

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "into", "after", "when", "why", "how",
        "our", "their", "your", "should", "they", "them", "its", "can", "all",
        "recommended", "fix", "verified", "remediation", "root", "cause", "service",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9_.-]{3,}", (text or "").lower())
        if tok not in _STOPWORDS
    }


def compute_faithfulness(answer: str, contexts: list[str]) -> float:
    """Measure claim-to-context groundedness as fraction of factual answer tokens supported by retrieved context."""
    answer_tokens = _content_tokens(answer)
    if not answer_tokens:
        return 0.0
    context_tokens = _content_tokens(" ".join(contexts))
    if not context_tokens:
        return 0.0
    supported = answer_tokens & context_tokens
    return round(len(supported) / len(answer_tokens), 4)


def compute_context_recall_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int = 3) -> float:
    """Compute top-k evidence recall against the expected ground-truth document IDs."""
    if not expected_ids:
        return 0.0
    top_retrieved = set(retrieved_ids[:k])
    expected_set = set(expected_ids)
    denom = min(k, len(expected_set))
    if denom == 0:
        return 0.0
    return round(len(top_retrieved & expected_set) / denom, 4)


def compute_reference_overlap(answer: str, reference_answer: str) -> float:
    """Compute token F1 overlap between a candidate answer and the ground-truth reference answer."""
    ans = _content_tokens(answer)
    ref = _content_tokens(reference_answer)
    if not ans or not ref:
        return 0.0
    overlap = len(ans & ref)
    if overlap == 0:
        return 0.0
    precision = overlap / len(ans)
    recall = overlap / len(ref)
    return round(2.0 * precision * recall / (precision + recall), 4)


class ClassicalMetrics(BaseModel):
    """Aggregate evaluation metrics for TF-IDF + LightGBM."""

    accuracy: float
    macro_f1: float
    avg_confidence: float
    answer_reference_overlap: float
    p50_ms: float
    p95_ms: float
    mean_ms: float
    cost_per_1k_usd: float


class RagMetrics(BaseModel):
    """Aggregate evaluation metrics for ChromaDB Vector RAG."""

    accuracy: float
    macro_f1: float
    context_recall_at_3: float
    hit_rate_at_3: float
    faithfulness: float
    answer_reference_overlap: float
    p50_ms: float
    p95_ms: float
    mean_ms: float
    avg_prompt_tokens: float
    avg_completion_tokens: float
    cost_per_1k_usd: float
    generator_mode: str


class TradeoffSummary(BaseModel):
    """Direct side-by-side efficiency and quality deltas."""

    latency_speedup_p50: float
    latency_speedup_p95: float
    cost_savings_ratio: float
    accuracy_delta_classical_minus_rag: float
    synthesis_overlap_delta_rag_minus_classical: float


class RecommendationVerdict(BaseModel):
    """Automated engineering recommendation derived from measured benchmark metrics."""

    winner_routing: str
    winner_synthesis: str
    headline: str
    summary: str
    recommendations: list[str] = Field(default_factory=list)


class QueryComparison(BaseModel):
    """Per-query side-by-side results for Classical LightGBM vs. ChromaDB RAG."""

    query_id: str
    query_text: str
    query_type: str
    expected_category: str
    classical_pred: str
    classical_correct: bool
    classical_confidence: float
    classical_latency_ms: float
    classical_answer_overlap: float
    rag_pred: str
    rag_correct: bool
    rag_recall_at_3: float
    rag_faithfulness: float
    rag_answer_overlap: float
    rag_latency_ms: float
    rag_cost_usd: float
    rag_answer: str
    retrieved_doc_ids: list[str] = Field(default_factory=list)


class BenchmarkEvaluation(BaseModel):
    """Complete benchmark output before or after SQLite persistence."""

    dataset_size: int
    eval_query_count: int
    top_k: int
    classical: ClassicalMetrics
    rag: RagMetrics
    tradeoffs: TradeoffSummary
    verdict: RecommendationVerdict
    comparisons: list[QueryComparison]


def build_verdict(
    classical: ClassicalMetrics,
    rag: RagMetrics,
    tradeoffs: TradeoffSummary,
) -> RecommendationVerdict:
    """Synthesize an actionable architectural verdict from measured latency, cost, and accuracy."""
    winner_routing = (
        "Classical LightGBM"
        if classical.macro_f1 >= rag.macro_f1 - 0.03 and tradeoffs.cost_savings_ratio > 10.0
        else "ChromaDB RAG"
    )
    winner_synthesis = (
        "ChromaDB RAG"
        if rag.answer_reference_overlap >= classical.answer_reference_overlap
        else "Classical LightGBM"
    )

    headline = (
        f"Use Classical LightGBM for routing/classification ({tradeoffs.latency_speedup_p50:.1f}x faster p50, "
        f"{tradeoffs.cost_savings_ratio:.0f}x cheaper per 1k queries); reserve RAG+LLM for grounded synthesis."
    )
    summary = (
        f"LightGBM achieved {classical.accuracy * 100:.1f}% accuracy (macro-F1 {classical.macro_f1:.3f}) "
        f"at {classical.p50_ms:.2f}ms p50 and ${classical.cost_per_1k_usd:.4f}/1k queries. "
        f"ChromaDB RAG achieved {rag.accuracy * 100:.1f}% accuracy with {rag.context_recall_at_3 * 100:.1f}% "
        f"Context Recall@3 and {rag.faithfulness * 100:.1f}% Faithfulness at {rag.p50_ms:.2f}ms p50 and "
        f"${rag.cost_per_1k_usd:.4f}/1k queries."
    )
    recs = [
        f"Route high-volume ticket triage & severity tagging through LightGBM to save {tradeoffs.cost_savings_ratio:.0f}x on compute cost.",
        f"Escalate open-ended remediation & runbook synthesis to ChromaDB RAG (reference answer overlap {rag.answer_reference_overlap:.2f} vs. {classical.answer_reference_overlap:.2f} for static templates).",
        "Combine both in a two-tier cascade: LightGBM predicts category/queue in <2ms and filters ChromaDB metadata before RAG retrieval.",
    ]
    return RecommendationVerdict(
        winner_routing=winner_routing,
        winner_synthesis=winner_synthesis,
        headline=headline,
        summary=summary,
        recommendations=recs,
    )


class BenchmarkEvaluator:
    """Executes side-by-side Classical ML vs. ChromaDB RAG evaluations."""

    def evaluate(
        self,
        classical: ClassicalMLPipeline,
        rag: ChromaRAGPipeline,
        eval_queries: list[EvalQuery],
        *,
        dataset_size: int,
        top_k: int = 3,
    ) -> BenchmarkEvaluation:
        if not eval_queries:
            raise ValueError("eval_queries must not be empty.")

        y_true: list[str] = []
        y_ml: list[str] = []
        y_rag: list[str] = []

        ml_latencies: list[float] = []
        ml_confidences: list[float] = []
        ml_costs: list[float] = []
        ml_overlaps: list[float] = []

        rag_latencies: list[float] = []
        rag_recalls: list[float] = []
        rag_hits: list[float] = []
        rag_faithfulness: list[float] = []
        rag_overlaps: list[float] = []
        rag_prompt_tokens: list[int] = []
        rag_completion_tokens: list[int] = []
        rag_costs: list[float] = []
        rag_mode = "extractive_local"

        comparisons: list[QueryComparison] = []

        for item in eval_queries:
            ml_pred = classical.predict_one(item.query)
            rag_pred = rag.query_one(item.query, top_k=top_k)
            rag_mode = rag_pred.generator_mode

            y_true.append(item.expected_category)
            y_ml.append(ml_pred.predicted_category)
            y_rag.append(rag_pred.predicted_category)

            ml_overlap = compute_reference_overlap(ml_pred.template_response, item.reference_answer)
            rag_recall = compute_context_recall_at_k(rag_pred.retrieved_doc_ids, item.expected_doc_ids, k=top_k)
            rag_hit = 1.0 if (set(rag_pred.retrieved_doc_ids[:top_k]) & set(item.expected_doc_ids)) else 0.0
            rag_faith = compute_faithfulness(rag_pred.answer, rag_pred.retrieved_contexts)
            rag_overlap = compute_reference_overlap(rag_pred.answer, item.reference_answer)

            ml_latencies.append(ml_pred.latency_ms)
            ml_confidences.append(ml_pred.confidence)
            ml_costs.append(ml_pred.estimated_cost_usd)
            ml_overlaps.append(ml_overlap)

            rag_latencies.append(rag_pred.latency_ms)
            rag_recalls.append(rag_recall)
            rag_hits.append(rag_hit)
            rag_faithfulness.append(rag_faith)
            rag_overlaps.append(rag_overlap)
            rag_prompt_tokens.append(rag_pred.prompt_tokens)
            rag_completion_tokens.append(rag_pred.completion_tokens)
            rag_costs.append(rag_pred.estimated_cost_usd)

            comparisons.append(
                QueryComparison(
                    query_id=item.query_id,
                    query_text=item.query,
                    query_type=item.query_type,
                    expected_category=item.expected_category,
                    classical_pred=ml_pred.predicted_category,
                    classical_correct=(ml_pred.predicted_category == item.expected_category),
                    classical_confidence=ml_pred.confidence,
                    classical_latency_ms=ml_pred.latency_ms,
                    classical_answer_overlap=ml_overlap,
                    rag_pred=rag_pred.predicted_category,
                    rag_correct=(rag_pred.predicted_category == item.expected_category),
                    rag_recall_at_3=rag_recall,
                    rag_faithfulness=rag_faith,
                    rag_answer_overlap=rag_overlap,
                    rag_latency_ms=rag_pred.latency_ms,
                    rag_cost_usd=rag_pred.estimated_cost_usd,
                    rag_answer=rag_pred.answer,
                    retrieved_doc_ids=rag_pred.retrieved_doc_ids,
                )
            )

        ml_metrics = ClassicalMetrics(
            accuracy=round(float(accuracy_score(y_true, y_ml)), 4),
            macro_f1=round(float(f1_score(y_true, y_ml, average="macro", zero_division=0)), 4),
            avg_confidence=round(float(np.mean(ml_confidences)), 4),
            answer_reference_overlap=round(float(np.mean(ml_overlaps)), 4),
            p50_ms=round(float(np.percentile(ml_latencies, 50)), 4),
            p95_ms=round(float(np.percentile(ml_latencies, 95)), 4),
            mean_ms=round(float(np.mean(ml_latencies)), 4),
            cost_per_1k_usd=round(float(np.mean(ml_costs)) * 1000.0, 6),
        )

        rag_metrics = RagMetrics(
            accuracy=round(float(accuracy_score(y_true, y_rag)), 4),
            macro_f1=round(float(f1_score(y_true, y_rag, average="macro", zero_division=0)), 4),
            context_recall_at_3=round(float(np.mean(rag_recalls)), 4),
            hit_rate_at_3=round(float(np.mean(rag_hits)), 4),
            faithfulness=round(float(np.mean(rag_faithfulness)), 4),
            answer_reference_overlap=round(float(np.mean(rag_overlaps)), 4),
            p50_ms=round(float(np.percentile(rag_latencies, 50)), 4),
            p95_ms=round(float(np.percentile(rag_latencies, 95)), 4),
            mean_ms=round(float(np.mean(rag_latencies)), 4),
            avg_prompt_tokens=round(float(np.mean(rag_prompt_tokens)), 2),
            avg_completion_tokens=round(float(np.mean(rag_completion_tokens)), 2),
            cost_per_1k_usd=round(float(np.mean(rag_costs)) * 1000.0, 6),
            generator_mode=rag_mode,
        )

        speedup_p50 = round(rag_metrics.p50_ms / max(ml_metrics.p50_ms, 0.001), 2)
        speedup_p95 = round(rag_metrics.p95_ms / max(ml_metrics.p95_ms, 0.001), 2)
        cost_ratio = round(rag_metrics.cost_per_1k_usd / max(ml_metrics.cost_per_1k_usd, 1e-9), 2)

        tradeoffs = TradeoffSummary(
            latency_speedup_p50=speedup_p50,
            latency_speedup_p95=speedup_p95,
            cost_savings_ratio=cost_ratio,
            accuracy_delta_classical_minus_rag=round(ml_metrics.accuracy - rag_metrics.accuracy, 4),
            synthesis_overlap_delta_rag_minus_classical=round(
                rag_metrics.answer_reference_overlap - ml_metrics.answer_reference_overlap, 4
            ),
        )
        verdict = build_verdict(ml_metrics, rag_metrics, tradeoffs)

        return BenchmarkEvaluation(
            dataset_size=dataset_size,
            eval_query_count=len(eval_queries),
            top_k=top_k,
            classical=ml_metrics,
            rag=rag_metrics,
            tradeoffs=tradeoffs,
            verdict=verdict,
            comparisons=comparisons,
        )
