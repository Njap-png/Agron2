"""BM25-based keyword retrieval for local memory records."""

from __future__ import annotations

import math
import re
from collections import Counter
from numbers import Real

from core.algorithms.retrieval_memory.interfaces import (
    MemoryQuery,
    MemoryStore,
    RetrievalResult,
)


class KeywordRetriever:
    """Retrieve and rank memories using the BM25 scoring algorithm."""

    def __init__(
        self,
        store: MemoryStore,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not isinstance(store, MemoryStore):
            raise TypeError("store must implement MemoryStore.")

        self._validate_parameter(k1, "k1")
        self._validate_parameter(b, "b")

        if k1 <= 0:
            raise ValueError("k1 must be positive.")

        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0 and 1.")

        self.store = store
        self.k1 = float(k1)
        self.b = float(b)

    @staticmethod
    def _validate_parameter(value: object, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")

        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")

    @staticmethod
    def tokenize(text: str) -> tuple[str, ...]:
        """Normalize text and extract Unicode word tokens."""
        if not isinstance(text, str):
            raise TypeError("text must be a string.")

        return tuple(re.findall(r"\w+", text.casefold()))

    @staticmethod
    def _matches_filters(
        metadata: dict | object,
        filters: dict | object,
    ) -> bool:
        """Match exact metadata values, including nested dot paths."""

        for path, expected in filters.items():
            current = metadata

            for key in path.split("."):
                if not isinstance(current, dict):
                    try:
                        current = current[key]
                    except (KeyError, TypeError, IndexError):
                        return False
                else:
                    if key not in current:
                        return False

                    current = current[key]

            if current != expected:
                return False

        return True

    def search(self, query: MemoryQuery) -> tuple[RetrievalResult, ...]:
        """Return the highest-scoring memories for a text query.

        Memories are ranked by BM25 score in descending order.
        Equal scores preserve their original storage order.
        """
        if not isinstance(query, MemoryQuery):
            raise TypeError("query must be a MemoryQuery.")

        if query.text is None:
            raise ValueError(
                "Keyword retrieval requires a text-based query."
            )

        query_tokens = self.tokenize(query.text)

        if not query_tokens:
            return ()

        query_frequencies = Counter(query_tokens)

        records = tuple(
            record
            for record in self.store.list_records()
            if self._matches_filters(record.metadata, query.filters)
        )

        if not records:
            return ()

        documents = [
            self.tokenize(record.content)
            for record in records
        ]

        document_frequencies = Counter(
            token
            for document in documents
            for token in set(document)
        )

        document_lengths = [len(document) for document in documents]
        average_length = (
            sum(document_lengths) / len(document_lengths)
        )

        total_documents = len(records)
        scored_records = []

        for index, (record, tokens) in enumerate(
            zip(records, documents)
        ):
            frequencies = Counter(tokens)
            document_length = document_lengths[index]
            score = 0.0

            for token, query_frequency in query_frequencies.items():
                term_frequency = frequencies.get(token, 0)

                if term_frequency == 0:
                    continue

                document_frequency = document_frequencies[token]

                inverse_document_frequency = math.log(
                    1.0
                    + (
                        total_documents - document_frequency + 0.5
                    )
                    / (document_frequency + 0.5)
                )

                length_normalization = (
                    1.0 - self.b
                    + self.b * document_length / average_length
                    if average_length > 0
                    else 1.0
                )

                denominator = (
                    term_frequency
                    + self.k1 * length_normalization
                )

                term_score = (
                    inverse_document_frequency
                    * (
                        term_frequency * (self.k1 + 1.0)
                        / denominator
                    )
                )

                score += query_frequency * term_score

            if query.min_score is not None and score < query.min_score:
                continue

            if score > 0.0:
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
