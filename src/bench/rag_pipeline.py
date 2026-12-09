"""ChromaDB Vector RAG Pipeline with deterministic offline embeddings & optional OpenAI/Gemini LLM adapters."""

from __future__ import annotations

import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

import chromadb
import httpx
import numpy as np
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import HashingVectorizer

from bench.dataset import CATEGORIES, CorpusDocument

GeneratorMode = Literal["extractive_local", "openai", "gemini"]

# Mid-tier hosted LLM API pricing model ($0.50 / 1M input tokens, $1.50 / 1M output tokens)
# plus modest vector-retrieval overhead for realistic cost-per-1k-queries benchmarking.
INPUT_TOKEN_USD = 0.50 / 1_000_000.0
OUTPUT_TOKEN_USD = 1.50 / 1_000_000.0
VECTOR_QUERY_OVERHEAD_USD = 0.00002

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "into", "after", "when", "why", "how",
        "our", "their", "your", "should", "they", "them", "its", "can", "all",
    }
)


class LocalHashedEmbeddingFunction(EmbeddingFunction[Documents]):
    """100% offline, deterministic L2-normalized hashed n-gram embeddings for ChromaDB."""

    def __init__(self, n_features: int = 384) -> None:
        self._n_features = n_features
        self._vectorizer = HashingVectorizer(
            n_features=n_features,
            ngram_range=(1, 2),
            norm="l2",
            alternate_sign=True,
            stop_words="english",
        )

    @staticmethod
    def name() -> str:
        return "local_hashed_tfidf"

    def get_config(self) -> dict[str, Any]:
        return {"n_features": self._n_features}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "LocalHashedEmbeddingFunction":
        return LocalHashedEmbeddingFunction(n_features=int(config.get("n_features", 384)))

    def __call__(self, input: Documents) -> Embeddings:
        matrix = self._vectorizer.transform(list(input))
        dense = matrix.toarray().astype(np.float32)
        return [row.tolist() for row in dense]


class RagPrediction(BaseModel):
    """Single-query output from ChromaDB vector retrieval + grounded generation."""

    query: str
    predicted_category: str
    answer: str
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    retrieved_contexts: list[str] = Field(default_factory=list)
    retrieval_scores: list[float] = Field(default_factory=list)
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    estimated_cost_usd: float
    generator_mode: GeneratorMode


def _estimate_tokens(text: str) -> int:
    words = len(re.findall(r"\S+", text))
    return max(1, int(round(words * 1.35)))


def _tokenize_meaningful(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9_.-]{3,}", text.lower())
        if tok not in _STOPWORDS
    }


def _generate_grounded_extractive_answer(
    query: str,
    contexts: list[str],
    metadatas: list[dict[str, Any]],
) -> tuple[str, str]:
    """Synthesize a strictly grounded answer from retrieved ChromaDB contexts + weighted category vote."""
    query_tokens = _tokenize_meaningful(query)
    cat_weights: dict[str, float] = defaultdict(float)

    best_sentences: list[tuple[float, str]] = []
    for rank, (ctx, meta) in enumerate(zip(contexts, metadatas)):
        rank_weight = 1.0 / (rank + 1.0)
        cat = str(meta.get("category", CATEGORIES[0]))
        cat_weights[cat] += rank_weight

        # Split context into factual sentences and score overlap with query + remediation signal
        for sentence in re.split(r"(?<=[.!?])\s+", ctx.strip()):
            s_clean = sentence.strip()
            if len(s_clean) < 15:
                continue
            s_tokens = _tokenize_meaningful(s_clean)
            overlap = len(query_tokens & s_tokens) / max(len(query_tokens), 1)
            bonus = 0.25 if ("remediation" in s_clean.lower() or "root cause" in s_clean.lower()) else 0.0
            score = (overlap + bonus) * rank_weight
            best_sentences.append((score, s_clean))

    best_sentences.sort(key=lambda item: item[0], reverse=True)
    selected: list[str] = []
    seen: set[str] = set()
    for _, sent in best_sentences:
        if sent not in seen:
            selected.append(sent)
            seen.add(sent)
        if len(selected) >= 2:
            break

    predicted_category = max(cat_weights.items(), key=lambda kv: kv[1])[0] if cat_weights else CATEGORIES[0]
    answer = " ".join(selected) if selected else (contexts[0][:320] if contexts else "No supporting runbook found.")
    return predicted_category, answer


def _call_openai_generator(api_key: str, query: str, contexts: list[str]) -> tuple[str, str, int, int]:
    joined_ctx = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts))
    system_prompt = (
        f"You are an incident triage assistant. Classify into one of {list(CATEGORIES)} and answer "
        "strictly using the provided context. Format first line as 'CATEGORY: <cat>' followed by the grounded answer."
    )
    user_prompt = f"Query: {query}\n\nRetrieved Context:\n{joined_ctx}"
    resp = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": os.getenv("OPENAI_RAG_MODEL", "gpt-4o-mini"),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 220,
        },
        timeout=20.0,
    )
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"]["content"].strip()
    usage = data.get("usage", {})
    prompt_tokens = int(usage.get("prompt_tokens", _estimate_tokens(system_prompt + user_prompt)))
    completion_tokens = int(usage.get("completion_tokens", _estimate_tokens(content)))
    cat_match = re.search(r"CATEGORY:\s*([a-z_]+)", content, re.IGNORECASE)
    predicted_cat = cat_match.group(1).lower() if cat_match and cat_match.group(1).lower() in CATEGORIES else CATEGORIES[0]
    cleaned_answer = re.sub(r"^CATEGORY:\s*[a-z_]+\s*", "", content, flags=re.IGNORECASE).strip()
    return predicted_cat, cleaned_answer, prompt_tokens, completion_tokens


def _call_gemini_generator(api_key: str, query: str, contexts: list[str]) -> tuple[str, str, int, int]:
    joined_ctx = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts))
    prompt = (
        f"Classify into one of {list(CATEGORIES)} and answer strictly from the context.\n"
        f"First line: CATEGORY: <cat>\n\nQuery: {query}\n\nContext:\n{joined_ctx}"
    )
    model = os.getenv("GEMINI_RAG_MODEL", "gemini-2.0-flash")
    resp = httpx.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=20.0,
    )
    resp.raise_for_status()
    data = resp.json()
    content = data["candidates"][0]["content"]["parts"][0]["text"].strip()
    usage = data.get("usageMetadata", {})
    prompt_tokens = int(usage.get("promptTokenCount", _estimate_tokens(prompt)))
    completion_tokens = int(usage.get("candidatesTokenCount", _estimate_tokens(content)))
    cat_match = re.search(r"CATEGORY:\s*([a-z_]+)", content, re.IGNORECASE)
    predicted_cat = cat_match.group(1).lower() if cat_match and cat_match.group(1).lower() in CATEGORIES else CATEGORIES[0]
    cleaned_answer = re.sub(r"^CATEGORY:\s*[a-z_]+\s*", "", content, flags=re.IGNORECASE).strip()
    return predicted_cat, cleaned_answer, prompt_tokens, completion_tokens


class ChromaRAGPipeline:
    """ChromaDB vector retrieval + grounded extractive/LLM generator with token & cost telemetry."""

    def __init__(
        self,
        *,
        persist_dir: Path | None = None,
        collection_name: str = "incident_runbooks",
        use_live_llm: bool = False,
    ) -> None:
        self.persist_dir = Path(persist_dir).resolve() if persist_dir else None
        self.collection_name = collection_name
        self.use_live_llm = use_live_llm
        self._embedding_fn = LocalHashedEmbeddingFunction(n_features=384)
        self._client = (
            chromadb.PersistentClient(path=str(self.persist_dir))
            if self.persist_dir is not None
            else chromadb.EphemeralClient()
        )
        self._collection: Any = None
        self._indexed_count = 0
        self._index_time_ms = 0.0

    @property
    def is_indexed(self) -> bool:
        return self._collection is not None and self._indexed_count > 0

    @property
    def indexed_count(self) -> int:
        return self._indexed_count

    def index_documents(self, documents: list[CorpusDocument]) -> dict[str, Any]:
        """Reset and index all corpus documents into ChromaDB using deterministic offline embeddings."""
        if not documents:
            raise ValueError("Cannot index an empty document list into ChromaDB.")

        t0 = time.perf_counter()
        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:
            pass

        self._collection = self._client.create_collection(
            name=self.collection_name,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

        # Upsert in batches for speed and low memory usage
        batch_size = 100
        for start in range(0, len(documents), batch_size):
            chunk = documents[start : start + batch_size]
            self._collection.add(
                ids=[doc.doc_id for doc in chunk],
                documents=[f"{doc.title}. {doc.content}" for doc in chunk],
                metadatas=[
                    {
                        "category": doc.category,
                        "subtopic": doc.subtopic,
                        "service": doc.service,
                        "severity": doc.severity,
                    }
                    for doc in chunk
                ],
            )

        self._indexed_count = len(documents)
        self._index_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "collection": self.collection_name,
            "indexed_documents": self._indexed_count,
            "index_time_ms": self._index_time_ms,
        }

    def query_one(self, query: str, *, top_k: int = 3) -> RagPrediction:
        """Retrieve top-k docs from ChromaDB, synthesize a grounded answer, and track tokens/latency/cost."""
        if not self.is_indexed:
            raise RuntimeError("ChromaRAGPipeline must be indexed before calling query_one().")

        t0 = time.perf_counter()
        k = max(1, min(int(top_k), self._indexed_count))
        raw = self._collection.query(query_texts=[query], n_results=k)

        doc_ids: list[str] = list(raw["ids"][0])
        contexts: list[str] = list(raw["documents"][0])
        metadatas: list[dict[str, Any]] = list(raw["metadatas"][0])
        distances: list[float] = list(raw["distances"][0]) if raw.get("distances") else [0.0] * len(doc_ids)
        scores = [round(max(0.0, 1.0 - float(d)), 4) for d in distances]

        generator_mode: GeneratorMode = "extractive_local"
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

        if self.use_live_llm and gemini_key:
            generator_mode = "gemini"
            predicted_category, answer, prompt_tokens, completion_tokens = _call_gemini_generator(
                gemini_key, query, contexts
            )
        elif self.use_live_llm and openai_key:
            generator_mode = "openai"
            predicted_category, answer, prompt_tokens, completion_tokens = _call_openai_generator(
                openai_key, query, contexts
            )
        else:
            predicted_category, answer = _generate_grounded_extractive_answer(query, contexts, metadatas)
            prompt_payload = f"System: Incident triage assistant.\nQuery: {query}\nContexts:\n" + "\n".join(contexts)
            prompt_tokens = _estimate_tokens(prompt_payload)
            completion_tokens = _estimate_tokens(answer)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        estimated_cost_usd = round(
            (prompt_tokens * INPUT_TOKEN_USD)
            + (completion_tokens * OUTPUT_TOKEN_USD)
            + VECTOR_QUERY_OVERHEAD_USD,
            8,
        )

        return RagPrediction(
            query=query,
            predicted_category=predicted_category,
            answer=answer,
            retrieved_doc_ids=doc_ids,
            retrieved_contexts=contexts,
            retrieval_scores=scores,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=estimated_cost_usd,
            generator_mode=generator_mode,
        )
