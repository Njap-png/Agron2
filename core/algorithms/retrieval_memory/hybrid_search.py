"""Hybrid keyword and vector retrieval using Reciprocal Rank Fusion."""

from __future__ import annotations

import math
from numbers import Real

from core.algorithms.retrieval_memory.interfaces import (
    MemoryQuery,
    MemoryStore,
    RetrievalResult,
)
from core.algorithms.retrieval_memory.keyword_search import KeywordRetriever
from core.algorithms.retrieval_memory.vector_search import VectorRetriever
from core.algorithms.retrieval_memory.ranking import reciprocal_rank_fusion


class HybridRetriever:
    """Combine keyword and vector rankings using weighted RRF."""

    def __init__(
        self,
        store: MemoryStore,
        keyword_weight: float = 1.0,
        vector_weight: float = 1.0,
        rrf_k: float = 60.0,
    ) -> None:
        if not isinstance(store, MemoryStore):
            raise TypeError("store must implement MemoryStore.")

        self._validate_parameter(keyword_weight, "keyword_weight")
        self._validate_parameter(vector_weight, "vector_weight")
        self._validate_parameter(rrf_k, "rrf_k")

        if keyword_weight <= 0:
            raise ValueError("keyword_weight must be positive.")

        if vector_weight <= 0:
            raise ValueError("vector_weight must be positive.")

        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive.")

        self.store = store
        self.keyword_weight = float(keyword_weight)
        self.vector_weight = float(vector_weight)
        self.rrf_k = float(rrf_k)

        self.keyword_retriever = KeywordRetriever(store)
        self.vector_retriever = VectorRetriever(store)

    @staticmethod
    def _validate_parameter(value: object, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")

        try:
            normalized = float(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"{name} must be finite.") from exc

        if not math.isfinite(normalized):
            raise ValueError(f"{name} must be finite.")

    def search(self, query: MemoryQuery) -> tuple[RetrievalResult, ...]:
        """Combine available retrieval rankings into one result."""
        if not isinstance(query, MemoryQuery):
            raise TypeError("query must be a MemoryQuery.")

        candidate_limit = len(self.store.list_records())

        if candidate_limit == 0:
            return ()

        rankings = []
        weights = []

        if query.text is not None:
            keyword_query = MemoryQuery(
                text=query.text,
                filters=query.filters,
                top_k=candidate_limit,
            )

            rankings.append(
                self.keyword_retriever.search(keyword_query)
            )
            weights.append(self.keyword_weight)

        if query.embedding is not None:
            vector_query = MemoryQuery(
                embedding=query.embedding,
                filters=query.filters,
                top_k=candidate_limit,
            )

            rankings.append(
                self.vector_retriever.search(vector_query)
            )
            weights.append(self.vector_weight)

        return reciprocal_rank_fusion(
            rankings=rankings,
            weights=weights,
            rrf_k=self.rrf_k,
            top_k=query.top_k,
            min_score=query.min_score,
        )
