"""High-level memory management built on pluggable storage and retrieval."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4
from collections.abc import Mapping

from core.algorithms.retrieval_memory.hybrid_search import HybridRetriever
from core.algorithms.retrieval_memory.interfaces import (
    MemoryQuery,
    MemoryRecord,
    MemoryStore,
    RetrievalResult,
)
from core.algorithms.retrieval_memory.keyword_search import KeywordRetriever
from core.algorithms.retrieval_memory.storage import InMemoryMemoryStore
from core.algorithms.retrieval_memory.vector_search import VectorRetriever


class MemoryManager:
    """Coordinate memory storage, retrieval, updates, and deletion."""

    def __init__(self, store: MemoryStore | None = None) -> None:
        if store is None:
            store = InMemoryMemoryStore()

        if not isinstance(store, MemoryStore):
            raise TypeError("store must implement MemoryStore.")

        self.store = store
        self.keyword_retriever = KeywordRetriever(store)
        self.vector_retriever = VectorRetriever(store)
        self.hybrid_retriever = HybridRetriever(store)

    def remember(
        self,
        content: str,
        metadata: Mapping[str, object] | None = None,
        embedding: tuple[float, ...] | list[float] | None = None,
        memory_id: str | None = None,
    ) -> MemoryRecord:
        """Create and store a memory, returning the stored record."""
        record = MemoryRecord(
            memory_id=memory_id if memory_id is not None else str(uuid4()),
            content=content,
            metadata={} if metadata is None else metadata,
            embedding=embedding,
        )

        self.store.add(record)
        return record

    def get(self, memory_id: str) -> MemoryRecord | None:
        """Retrieve one memory by its identifier."""
        return self.store.get(memory_id)

    def update(self, record: MemoryRecord) -> None:
        """Replace an existing memory record."""
        if not isinstance(record, MemoryRecord):
            raise TypeError("record must be a MemoryRecord.")

        self.store.update(record)

    def forget(self, memory_id: str) -> bool:
        """Delete a memory and report whether it existed."""
        return self.store.delete(memory_id)

    def list_memories(self) -> tuple[MemoryRecord, ...]:
        """Return an immutable snapshot of all stored memories."""
        return self.store.list_records()

    def search(
        self,
        query: MemoryQuery,
    ) -> tuple[RetrievalResult, ...]:
        """Select the appropriate retriever for the supplied query."""
        if not isinstance(query, MemoryQuery):
            raise TypeError("query must be a MemoryQuery.")

        if query.text is not None and query.embedding is not None:
            return self.hybrid_retriever.search(query)

        if query.text is not None:
            return self.keyword_retriever.search(query)

        return self.vector_retriever.search(query)
