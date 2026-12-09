export interface ClassicalMetrics {
  accuracy: number;
  macro_f1: number;
  avg_confidence: number;
  answer_reference_overlap: number;
  p50_ms: number;
  p95_ms: number;
  mean_ms: number;
  cost_per_1k_usd: number;
}

export interface RagMetrics {
  accuracy: number;
  macro_f1: number;
  context_recall_at_3: number;
  hit_rate_at_3: number;
  faithfulness: number;
  answer_reference_overlap: number;
  p50_ms: number;
  p95_ms: number;
  mean_ms: number;
  avg_prompt_tokens: number;
  avg_completion_tokens: number;
  cost_per_1k_usd: number;
  generator_mode: string;
}

export interface TradeoffSummary {
  latency_speedup_p50: number;
  latency_speedup_p95: number;
  cost_savings_ratio: number;
  accuracy_delta_classical_minus_rag: number;
  synthesis_overlap_delta_rag_minus_classical: number;
}

export interface RecommendationVerdict {
  winner_routing: string;
  winner_synthesis: string;
  headline: string;
  summary: string;
  recommendations: string[];
}

export interface QueryComparison {
  query_id: string;
  query_text: string;
  query_type: string;
  expected_category: string;
  classical_pred: string;
  classical_correct: boolean;
  classical_confidence: number;
  classical_latency_ms: number;
  classical_answer_overlap: number;
  rag_pred: string;
  rag_correct: boolean;
  rag_recall_at_3: number;
  rag_faithfulness: number;
  rag_answer_overlap: number;
  rag_latency_ms: number;
  rag_cost_usd: number;
  rag_answer: string;
  retrieved_doc_ids: string[];
}

export interface BenchmarkRunDetail {
  run_id: string;
  created_at: string;
  dataset_size: number;
  eval_query_count: number;
  top_k: number;
  classical: ClassicalMetrics;
  rag: RagMetrics;
  tradeoffs: TradeoffSummary;
  verdict: RecommendationVerdict;
  comparisons: QueryComparison[];
}

export interface SingleQueryCompareResponse {
  query: string;
  top_k: number;
  classical: {
    predicted_category: string;
    confidence: number;
    template_response: string;
    latency_ms: number;
    estimated_cost_usd: number;
  };
  rag: {
    predicted_category: string;
    answer: string;
    retrieved_doc_ids: string[];
    faithfulness: number;
    prompt_tokens: number;
    completion_tokens: number;
    latency_ms: number;
    estimated_cost_usd: number;
    generator_mode: string;
  };
  comparison: {
    category_agreement: boolean;
    latency_speedup_classical: number;
    cost_savings_ratio_classical: number;
  };
}
