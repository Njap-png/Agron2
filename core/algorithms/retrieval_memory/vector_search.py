"""Cosine-similarity-based vector retrieval for local memory records."""

from __future__ import annotations

from collections.abc import Mapping

from core.algorithms.retrieval_memory.interfaces import (
    MemoryQuery,
    MemoryStore,
    RetrievalResult,
)
from core.algorithms.retrieval_memory.similarity import cosine_similarity


class VectorRetriever:
    """Retrieve memories using precomputed vector embeddings."""

    def __init__(self, store: MemoryStore) -> None:
        if not isinstance(store, MemoryStore):
            raise TypeError("store must implement MemoryStore.")

        self.store = store

    @staticmethod
    def _matches_filters(
        metadata: Mapping[str, object],
        filters: Mapping[str, object],
    ) -> bool:
        """Match exact metadata values, including nested dot paths."""
        for path, expected in filters.items():
            current: object = metadata

            for key in path.split("."):
                if not isinstance(current, Mapping) or key not in current:
                    return False

                current = current[key]

            if current != expected:
                return False

        return True

    def search(self, query: MemoryQuery) -> tuple[RetrievalResult, ...]:
        """Return memories ranked by cosine similarity."""
        if not isinstance(query, MemoryQuery):
            raise TypeError("query must be a MemoryQuery.")

        if query.embedding is None:
            raise ValueError(
                "Vector retrieval requires a query embedding."
            )

        scored_records = []

        for index, record in enumerate(self.store.list_records()):
            if record.embedding is None:
                continue

            if not self._matches_filters(record.metadata, query.filters):
                continue

            score = cosine_similarity(
                query.embedding,
                record.embedding,
            )

            if query.min_score is not None and score < query.min_score:
                continue

            scored_records.append((index, record, score))

        scored_records.sort(
            key=lambda item: (-item[2], item[0])
        )

        return tuple(
            RetrievalResult(
                record=record,
                score=score,
                rank=rank,
            )
            for rank, (_, record, score) in enumerate(
                scored_records[:query.top_k],
                start=1,
            )
        )
