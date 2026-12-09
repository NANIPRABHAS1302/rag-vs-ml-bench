"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { BenchmarkRunDetail, SingleQueryCompareResponse } from "@/lib/types";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000";

export default function BenchmarkDashboard() {
  const [run, setRun] = useState<BenchmarkRunDetail | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [queryText, setQueryText] = useState(
    "Production API is throwing PostgreSQL FATAL too many clients already errors under load."
  );
  const [comparing, setComparing] = useState(false);
  const [compareResult, setCompareResult] = useState<SingleQueryCompareResponse | null>(null);

  const loadLatest = useCallback(async () => {
    try {
      const listRes = await fetch(`${API_BASE}/api/benchmarks?limit=1`);
      if (!listRes.ok) return;
      const listData = await listRes.json();
      if (listData.runs?.length) {
        const detailRes = await fetch(`${API_BASE}/api/benchmarks/${listData.runs[0].run_id}`);
        if (detailRes.ok) {
          setRun(await detailRes.json());
        }
      }
    } catch {
      // Backend may not be started yet during initial client render.
    }
  }, []);

  useEffect(() => {
    loadLatest();
  }, [loadLatest]);

  async function handleRunBenchmark() {
    setRunning(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/api/benchmarks/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ top_k: 3 }),
      });
      if (!res.ok) throw new Error(`Benchmark request failed (HTTP ${res.status})`);
      const detail: BenchmarkRunDetail = await res.json();
      setRun(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to reach FastAPI backend.");
    } finally {
      setRunning(false);
    }
  }

  async function handleCompareQuery() {
    if (!queryText.trim()) return;
    setComparing(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/api/query/compare`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: queryText, top_k: 3 }),
      });
      if (!res.ok) throw new Error(`Comparison request failed (HTTP ${res.status})`);
      setCompareResult(await res.json());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Comparison failed.");
    } finally {
      setComparing(false);
    }
  }

  const qualityChartData = run
    ? [
        {
          metric: "Accuracy (%)",
          LightGBM: Number((run.classical.accuracy * 100).toFixed(1)),
          RAG: Number((run.rag.accuracy * 100).toFixed(1)),
        },
        {
          metric: "Macro F1 (%)",
          LightGBM: Number((run.classical.macro_f1 * 100).toFixed(1)),
          RAG: Number((run.rag.macro_f1 * 100).toFixed(1)),
        },
        {
          metric: "Synthesis Overlap (%)",
          LightGBM: Number((run.classical.answer_reference_overlap * 100).toFixed(1)),
          RAG: Number((run.rag.answer_reference_overlap * 100).toFixed(1)),
        },
        {
          metric: "RAG Faithfulness (%)",
          LightGBM: 0,
          RAG: Number((run.rag.faithfulness * 100).toFixed(1)),
        },
      ]
    : [];

  const latencyChartData = run
    ? [
        { metric: "p50 (ms)", LightGBM: run.classical.p50_ms, RAG: run.rag.p50_ms },
        { metric: "p95 (ms)", LightGBM: run.classical.p95_ms, RAG: run.rag.p95_ms },
        { metric: "Mean (ms)", LightGBM: run.classical.mean_ms, RAG: run.rag.mean_ms },
      ]
    : [];

  const costChartData = run
    ? [
        {
          metric: "USD / 1,000 Queries",
          LightGBM: run.classical.cost_per_1k_usd,
          RAG: run.rag.cost_per_1k_usd,
        },
      ]
    : [];

  return (
    <div className="min-h-screen text-zinc-100">
      <header className="sticky top-0 z-20 border-b border-red-950 bg-obsidian/95 px-6 py-4 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <span className="h-3 w-3 rounded-sm bg-crimson shadow-[0_0_12px_#ef233c]" />
            <h1 className="font-mono text-sm font-bold uppercase tracking-widest">
              rag-vs-ml-bench <span className="text-crimson">// lightgbm vs chromadb rag</span>
            </h1>
          </div>
          <div className="flex items-center gap-3">
            <span className="rounded border border-zinc-800 bg-elevated px-3 py-1 font-mono text-xs text-zinc-400">
              API: {API_BASE}
            </span>
            <button
              type="button"
              onClick={handleRunBenchmark}
              disabled={running}
              className="rounded-md bg-crimson px-4 py-2 font-mono text-xs font-bold uppercase tracking-wider text-white transition hover:bg-red-700 disabled:opacity-50"
            >
              {running ? "Running Benchmark..." : "Run 60-Query Benchmark"}
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto flex max-w-7xl flex-col gap-6 px-6 py-6">
        {error && (
          <div className="rounded-lg border border-red-800 bg-red-950/40 px-4 py-3 font-mono text-xs text-red-300">
            {error} — Ensure FastAPI is running on {API_BASE}.
          </div>
        )}

        <section className="rounded-lg border border-red-950 border-l-4 border-l-crimson bg-panel p-5">
          <p className="font-mono text-xs uppercase tracking-widest text-red-300">
            Automated Architectural Verdict
          </p>
          <h2 className="mt-1 text-lg font-bold text-white">
            {run
              ? run.verdict.headline
              : "Run the 60-query benchmark to quantify when LightGBM beats RAG+LLM."}
          </h2>
          <p className="mt-1 text-sm text-zinc-400">
            {run
              ? run.verdict.summary
              : "360 labeled incident/support runbooks · 60 unseen queries · measures Accuracy, Macro-F1, Recall@3, Faithfulness, p50/p95 Latency, and USD/1k queries."}
          </p>
        </section>

        <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-lg border border-zinc-800 border-t-2 border-t-emerald-500 bg-panel p-4">
            <p className="font-mono text-xs uppercase text-zinc-500">LightGBM Accuracy / F1</p>
            <p className="mt-2 font-mono text-2xl font-bold text-emerald-400">
              {run ? `${(run.classical.accuracy * 100).toFixed(1)}%` : "--"}
            </p>
            <p className="mt-1 font-mono text-xs text-zinc-400">
              {run
                ? `F1 ${run.classical.macro_f1.toFixed(3)} · p50 ${run.classical.p50_ms.toFixed(2)}ms`
                : "Sub-ms CPU inference"}
            </p>
          </div>

          <div className="rounded-lg border border-zinc-800 border-t-2 border-t-crimson bg-panel p-4">
            <p className="font-mono text-xs uppercase text-zinc-500">ChromaDB RAG Accuracy</p>
            <p className="mt-2 font-mono text-2xl font-bold text-red-400">
              {run ? `${(run.rag.accuracy * 100).toFixed(1)}%` : "--"}
            </p>
            <p className="mt-1 font-mono text-xs text-zinc-400">
              {run
                ? `Recall@3 ${(run.rag.context_recall_at_3 * 100).toFixed(1)}% · Faithfulness ${(run.rag.faithfulness * 100).toFixed(1)}%`
                : "Vector retrieval + synthesis"}
            </p>
          </div>

          <div className="rounded-lg border border-zinc-800 border-t-2 border-t-emerald-500 bg-panel p-4">
            <p className="font-mono text-xs uppercase text-zinc-500">Latency Speedup (p50)</p>
            <p className="mt-2 font-mono text-2xl font-bold text-white">
              {run ? `${run.tradeoffs.latency_speedup_p50.toFixed(1)}x` : "--"}
            </p>
            <p className="mt-1 font-mono text-xs text-zinc-400">Classical LightGBM vs RAG</p>
          </div>

          <div className="rounded-lg border border-zinc-800 border-t-2 border-t-crimson bg-panel p-4">
            <p className="font-mono text-xs uppercase text-zinc-500">Cost Savings Ratio</p>
            <p className="mt-2 font-mono text-2xl font-bold text-white">
              {run ? `${run.tradeoffs.cost_savings_ratio.toFixed(0)}x` : "--"}
            </p>
            <p className="mt-1 font-mono text-xs text-zinc-400">
              {run
                ? `$${run.classical.cost_per_1k_usd.toFixed(4)} vs $${run.rag.cost_per_1k_usd.toFixed(4)} / 1k`
                : "Estimated USD per 1,000 queries"}
            </p>
          </div>
        </section>

        {run && (
          <section className="grid grid-cols-1 gap-6 lg:grid-cols-3">
            <div className="rounded-lg border border-zinc-800 bg-panel p-4">
              <h3 className="mb-3 font-mono text-xs font-bold uppercase tracking-wider text-zinc-300">
                Accuracy, F1 &amp; Groundedness (%)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={qualityChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#272733" />
                    <XAxis dataKey="metric" stroke="#a1a1aa" fontSize={11} />
                    <YAxis stroke="#a1a1aa" fontSize={11} domain={[0, 100]} />
                    <Tooltip contentStyle={{ backgroundColor: "#101014", borderColor: "#272733" }} />
                    <Legend />
                    <Bar dataKey="LightGBM" fill="#22c55e" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="RAG" fill="#ef233c" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-lg border border-zinc-800 bg-panel p-4">
              <h3 className="mb-3 font-mono text-xs font-bold uppercase tracking-wider text-zinc-300">
                Latency Profile (ms — Lower is Better)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={latencyChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#272733" />
                    <XAxis dataKey="metric" stroke="#a1a1aa" fontSize={11} />
                    <YAxis stroke="#a1a1aa" fontSize={11} />
                    <Tooltip contentStyle={{ backgroundColor: "#101014", borderColor: "#272733" }} />
                    <Legend />
                    <Bar dataKey="LightGBM" fill="#22c55e" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="RAG" fill="#ef233c" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-lg border border-zinc-800 bg-panel p-4">
              <h3 className="mb-3 font-mono text-xs font-bold uppercase tracking-wider text-zinc-300">
                Cost per 1,000 Queries (USD)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={costChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#272733" />
                    <XAxis dataKey="metric" stroke="#a1a1aa" fontSize={11} />
                    <YAxis stroke="#a1a1aa" fontSize={11} />
                    <Tooltip contentStyle={{ backgroundColor: "#101014", borderColor: "#272733" }} />
                    <Legend />
                    <Bar dataKey="LightGBM" fill="#22c55e" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="RAG" fill="#ef233c" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>
        )}

        <section className="rounded-lg border border-zinc-800 bg-panel p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h3 className="font-mono text-xs font-bold uppercase tracking-wider text-zinc-200">
              Live Side-by-Side Query Comparison
            </h3>
            <span className="rounded border border-red-900 bg-red-950/40 px-2 py-0.5 font-mono text-xs text-red-300">
              POST /api/query/compare
            </span>
          </div>
          <div className="flex flex-col gap-3 sm:flex-row">
            <input
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              placeholder="Enter any support ticket or incident description..."
              className="flex-1 rounded-md border border-zinc-800 bg-obsidian px-3 py-2 font-mono text-xs text-zinc-100 focus:border-crimson focus:outline-none"
            />
            <button
              type="button"
              onClick={handleCompareQuery}
              disabled={comparing}
              className="rounded-md bg-crimson px-4 py-2 font-mono text-xs font-bold uppercase text-white hover:bg-red-700 disabled:opacity-50"
            >
              {comparing ? "Comparing..." : "Compare Live"}
            </button>
          </div>

          {compareResult && (
            <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
              <div className="rounded-md border border-zinc-800 border-l-2 border-l-emerald-500 bg-obsidian p-4">
                <p className="font-mono text-xs font-bold uppercase text-emerald-400">
                  Classical LightGBM ({compareResult.classical.latency_ms.toFixed(3)} ms)
                </p>
                <p className="mt-2 font-mono text-sm text-white">
                  Category: {compareResult.classical.predicted_category} (
                  {(compareResult.classical.confidence * 100).toFixed(1)}%)
                </p>
                <p className="mt-2 text-xs text-zinc-400">
                  {compareResult.classical.template_response}
                </p>
              </div>
              <div className="rounded-md border border-zinc-800 border-l-2 border-l-crimson bg-obsidian p-4">
                <p className="font-mono text-xs font-bold uppercase text-red-400">
                  ChromaDB RAG ({compareResult.rag.latency_ms.toFixed(3)} ms · Faithfulness{" "}
                  {(compareResult.rag.faithfulness * 100).toFixed(0)}%)
                </p>
                <p className="mt-2 font-mono text-sm text-white">
                  Category: {compareResult.rag.predicted_category} · Docs:{" "}
                  {compareResult.rag.retrieved_doc_ids.join(", ")}
                </p>
                <p className="mt-2 text-xs text-zinc-300">{compareResult.rag.answer}</p>
              </div>
            </div>
          )}
        </section>

        {run && (
          <section className="overflow-hidden rounded-lg border border-zinc-800 bg-panel">
            <div className="flex items-center justify-between border-b border-zinc-800 bg-elevated px-4 py-3">
              <h3 className="font-mono text-xs font-bold uppercase tracking-wider">
                Per-Query Evaluation Diffs ({run.comparisons.length} Queries)
              </h3>
              <span className="font-mono text-xs text-zinc-400">{run.run_id}</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-xs">
                <thead className="bg-obsidian text-zinc-500">
                  <tr>
                    <th className="px-3 py-2">ID</th>
                    <th className="px-3 py-2">Type</th>
                    <th className="px-3 py-2">Query</th>
                    <th className="px-3 py-2">Expected</th>
                    <th className="px-3 py-2">LightGBM</th>
                    <th className="px-3 py-2">RAG</th>
                    <th className="px-3 py-2">Recall@3</th>
                    <th className="px-3 py-2">Faithful</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-800/70">
                  {run.comparisons.slice(0, 20).map((row) => (
                    <tr key={row.query_id} className="hover:bg-crimson/5">
                      <td className="px-3 py-2 text-zinc-400">{row.query_id}</td>
                      <td className="px-3 py-2 text-zinc-400">{row.query_type}</td>
                      <td className="max-w-xs truncate px-3 py-2 text-zinc-200">{row.query_text}</td>
                      <td className="px-3 py-2 text-zinc-300">{row.expected_category}</td>
                      <td
                        className={`px-3 py-2 ${row.classical_correct ? "text-emerald-400" : "text-red-400"}`}
                      >
                        {row.classical_pred}
                      </td>
                      <td className={`px-3 py-2 ${row.rag_correct ? "text-emerald-400" : "text-red-400"}`}>
                        {row.rag_pred}
                      </td>
                      <td className="px-3 py-2">{(row.rag_recall_at_3 * 100).toFixed(0)}%</td>
                      <td className="px-3 py-2">{(row.rag_faithfulness * 100).toFixed(0)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
