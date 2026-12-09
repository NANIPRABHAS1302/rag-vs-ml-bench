import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "rag-vs-ml-bench // Classical LightGBM vs ChromaDB RAG",
  description:
    "Evaluated RAG & LLM-vs-Classical ML benchmark harness measuring accuracy, faithfulness, p50/p95 latency, and cost-per-1k-queries.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="antialiased selection:bg-crimson/40 selection:text-white">{children}</body>
    </html>
  );
}
