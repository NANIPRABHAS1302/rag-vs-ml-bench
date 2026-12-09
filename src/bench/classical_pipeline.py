"""Classical ML Pipeline: TF-IDF + LSA + Scale-Invariant Class-Centroid features with LightGBM."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import lightgbm as lgb
import numpy as np
from pydantic import BaseModel, Field
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, Normalizer

from bench.dataset import CorpusDocument

# Amortized CPU compute cost: ~$0.05/hr single vCPU handling ~100,000+ LightGBM predictions/hr
# -> ~$0.0005 per 1,000 queries ($5e-7 per query).
CLASSICAL_COST_PER_1K_USD = 0.0005
CLASSICAL_COST_PER_QUERY_USD = CLASSICAL_COST_PER_1K_USD / 1000.0


class ClassicalPrediction(BaseModel):
    """Single-query prediction output from the TF-IDF + LightGBM pipeline."""

    query: str
    predicted_category: str
    confidence: float = Field(ge=0.0, le=1.0)
    top_3_probabilities: dict[str, float] = Field(default_factory=dict)
    template_response: str
    latency_ms: float
    estimated_cost_usd: float


class ClassicalMLPipeline:
    """TF-IDF + LSA + Scale-Invariant Class-Centroid features feeding a fast LightGBM classifier."""

    def __init__(self, *, random_state: int = 42, svd_components: int = 24) -> None:
        self.random_state = random_state
        self.svd_components = svd_components
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=2500,
            max_df=0.85,
            sublinear_tf=True,
            stop_words="english",
        )
        self.svd = TruncatedSVD(n_components=svd_components, random_state=random_state)
        self.normalizer = Normalizer(copy=False)
        self.label_encoder = LabelEncoder()
        self.model = lgb.LGBMClassifier(
            objective="multiclass",
            n_estimators=25,
            learning_rate=0.12,
            num_leaves=8,
            max_depth=3,
            min_child_samples=5,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=random_state,
            verbose=-1,
            n_jobs=1,
        )
        self._is_fitted = False
        self._train_time_ms = 0.0
        self._category_templates: dict[str, str] = {}
        self._classes: list[str] = []
        self._class_centroids_T: np.ndarray | None = None
        self._svd_components_T: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def train_time_ms(self) -> float:
        return self._train_time_ms

    def _featurize(self, x_tfidf: Any) -> np.ndarray:
        """Compute dense LSA + length-invariant relative class-centroid similarity features."""
        assert self._class_centroids_T is not None
        assert self._svd_components_T is not None

        # Fast direct sparse-dense matrix multiply for LSA projection + L2 row normalization.
        lsa = np.asarray(x_tfidf.dot(self._svd_components_T), dtype=np.float32)
        lsa_norms = np.linalg.norm(lsa, axis=1, keepdims=True)
        lsa = np.divide(lsa, np.maximum(lsa_norms, 1e-6))

        # Scale-invariant relative centroid similarities (eliminates doc-length vs short-query shift).
        raw_sims = np.asarray(x_tfidf.dot(self._class_centroids_T), dtype=np.float32)
        row_max = np.maximum(raw_sims.max(axis=1, keepdims=True), 1e-6)
        rel_sims = raw_sims / row_max
        margins = rel_sims - rel_sims.mean(axis=1, keepdims=True)

        return np.hstack([lsa, rel_sims, margins]).astype(np.float32)

    def fit(self, documents: list[CorpusDocument]) -> dict[str, Any]:
        """Train TF-IDF, LSA + class centroids, and LightGBM classifier strictly on training corpus."""
        if not documents:
            raise ValueError("Cannot train ClassicalMLPipeline on an empty document list.")

        t0 = time.perf_counter()
        texts = [f"{doc.title} {doc.content} {' '.join(doc.tags)}" for doc in documents]
        labels = [doc.category for doc in documents]

        x_tfidf = self.vectorizer.fit_transform(texts)
        y_train = self.label_encoder.fit_transform(labels)
        self._classes = [str(c) for c in self.label_encoder.classes_]

        n_comp = min(self.svd_components, max(2, min(x_tfidf.shape) - 1))
        self.svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        self.svd.fit(x_tfidf)
        self._svd_components_T = self.svd.components_.T.astype(np.float32)

        # Compute L2-normalized TF-IDF class centroids strictly from training documents.
        centroids: list[np.ndarray] = []
        for class_idx in range(len(self._classes)):
            mask = y_train == class_idx
            mean_vec = np.asarray(x_tfidf[mask].mean(axis=0), dtype=np.float32).ravel()
            norm = float(np.linalg.norm(mean_vec))
            centroids.append(mean_vec / norm if norm > 0 else mean_vec)
        self._class_centroids_T = np.vstack(centroids).T.astype(np.float32)

        x_train_dense = self._featurize(x_tfidf)
        self.model.fit(x_train_dense, y_train)
        # Warm up LightGBM native booster once at startup so inference latency reflects steady state.
        _ = self.model.booster_.predict(x_train_dense[:1], num_threads=1)
        self._is_fitted = True
        self._train_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Build concise per-category routing templates from corpus resolutions.
        grouped: dict[str, list[str]] = defaultdict(list)
        for doc in documents:
            if doc.resolution not in grouped[doc.category]:
                grouped[doc.category].append(doc.resolution)
        self._category_templates = {
            cat: f"Routed to queue '{cat}'. Standard playbook: {grouped[cat][0]}"
            for cat in grouped
        }

        return {
            "num_documents": len(documents),
            "num_classes": len(self._classes),
            "vocab_size": len(self.vectorizer.vocabulary_),
            "lsa_components": n_comp,
            "train_time_ms": self._train_time_ms,
        }

    def predict_one(self, query: str) -> ClassicalPrediction:
        """Classify a single query using LightGBM booster directly for low-latency CPU inference."""
        if not self._is_fitted:
            raise RuntimeError("ClassicalMLPipeline must be fitted before calling predict_one().")

        t0 = time.perf_counter()
        x_tfidf = self.vectorizer.transform([query])
        x_dense = self._featurize(x_tfidf)
        probs = np.asarray(self.model.booster_.predict(x_dense, num_threads=1)[0], dtype=np.float64)

        top_idx = int(np.argmax(probs))
        predicted_category = self._classes[top_idx]
        confidence = round(float(probs[top_idx]), 4)

        top_3_indices = np.argsort(probs)[::-1][:3]
        top_3 = {self._classes[int(i)]: round(float(probs[int(i)]), 4) for i in top_3_indices}
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        return ClassicalPrediction(
            query=query,
            predicted_category=predicted_category,
            confidence=confidence,
            top_3_probabilities=top_3,
            template_response=self._category_templates.get(
                predicted_category,
                f"Routed to queue '{predicted_category}'.",
            ),
            latency_ms=latency_ms,
            estimated_cost_usd=CLASSICAL_COST_PER_QUERY_USD,
        )
