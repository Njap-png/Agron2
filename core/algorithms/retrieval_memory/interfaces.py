"""Validated interfaces for retrieval and memory algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import isfinite
from numbers import Real
from types import MappingProxyType


def _validate_text(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string.")

    if not value.strip():
        raise ValueError(f"{label} cannot be empty.")

    return value.strip()


def _validate_finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{label} must be a real number.")

    normalized = float(value)

    if not isfinite(normalized):
        raise ValueError(f"{label} must be finite.")

    return normalized


def _freeze_value(value: object, label: str) -> object:
    """Defensively copy and freeze supported metadata values."""

    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        return _validate_finite_number(value, label)

    if isinstance(value, Mapping):
        frozen = {}

        for key, item in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(
                    f"{label} mapping keys must be non-empty strings."
                )

            frozen[key] = _freeze_value(item, f"{label}.{key}")

        return MappingProxyType(frozen)

    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_value(item, f"{label}[{index}]")
            for index, item in enumerate(value)
        )

    raise TypeError(
        f"{label} contains an unsupported metadata value: "
        f"{type(value).__name__}."
    )


def _freeze_metadata(metadata: Mapping[str, object]) -> Mapping[str, object]:
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping.")

    frozen = {}

    for key, value in metadata.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Metadata keys must be non-empty strings.")

        frozen[key] = _freeze_value(value, f"metadata.{key}")

    return MappingProxyType(frozen)


def _validate_embedding(
    embedding: object,
    label: str = "embedding",
) -> tuple[float, ...] | None:
    if embedding is None:
        return None

    if not isinstance(embedding, (tuple, list)):
        raise TypeError(f"{label} must be a tuple, list, or None.")

    if not embedding:
        raise ValueError(f"{label} cannot be empty.")

    return tuple(
        _validate_finite_number(value, f"{label}[{index}]")
        for index, value in enumerate(embedding)
    )


def _validate_datetime(value: object, label: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{label} must be a datetime.")

    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-aware.")

    return value


@dataclass(frozen=True)
class MemoryRecord:
    """One immutable piece of information stored in memory."""

    memory_id: str
    content: str
    metadata: Mapping[str, object] = field(default_factory=dict)
    embedding: tuple[float, ...] | None = None
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    updated_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "memory_id", _validate_text(self.memory_id, "memory_id")
        )
        object.__setattr__(
            self, "content", _validate_text(self.content, "content")
        )
        object.__setattr__(
            self, "metadata", _freeze_metadata(self.metadata)
        )
        object.__setattr__(
            self, "embedding", _validate_embedding(self.embedding)
        )

        created_at = _validate_datetime(self.created_at, "created_at")
        object.__setattr__(self, "created_at", created_at)

        if self.updated_at is not None:
            updated_at = _validate_datetime(
                self.updated_at, "updated_at"
            )

            if updated_at < created_at:
                raise ValueError(
                    "updated_at cannot be earlier than created_at."
                )

            object.__setattr__(self, "updated_at", updated_at)


@dataclass(frozen=True)
class MemoryQuery:
    """Defines a text or vector retrieval request."""

    text: str | None = None
    embedding: tuple[float, ...] | None = None
    filters: Mapping[str, object] = field(default_factory=dict)
    top_k: int = 5
    min_score: float | None = None

    def __post_init__(self) -> None:
        if self.text is not None:
            object.__setattr__(
                self, "text", _validate_text(self.text, "text")
            )

        object.__setattr__(
            self, "embedding", _validate_embedding(
                self.embedding, "query embedding"
            )
        )

        if self.text is None and self.embedding is None:
            raise ValueError(
                "A memory query must contain text, an embedding, or both."
            )

        object.__setattr__(
            self, "filters", _freeze_metadata(self.filters)
        )

        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int):
            raise TypeError("top_k must be an integer.")

        if self.top_k <= 0:
            raise ValueError("top_k must be positive.")

        if self.min_score is not None:
            object.__setattr__(
                self,
                "min_score",
                _validate_finite_number(self.min_score, "min_score"),
            )


@dataclass(frozen=True)
class RetrievalResult:
    """One retrieved memory and its relevance information."""

    record: MemoryRecord
    score: float
    rank: int

    def __post_init__(self) -> None:
        if not isinstance(self.record, MemoryRecord):
            raise TypeError("record must be a MemoryRecord.")

        object.__setattr__(
            self, "score", _validate_finite_number(self.score, "score")
        )

        if isinstance(self.rank, bool) or not isinstance(self.rank, int):
            raise TypeError("rank must be an integer.")

        if self.rank <= 0:
            raise ValueError("rank must be positive.")


class MemoryStore(ABC):
    """Abstract contract for pluggable memory storage backends."""

    @abstractmethod
    def add(self, record: MemoryRecord) -> None:
        """Store a new memory record."""

    @abstractmethod
    def get(self, memory_id: str) -> MemoryRecord | None:
        """Retrieve one record by its identifier."""

    @abstractmethod
    def update(self, record: MemoryRecord) -> None:
        """Replace an existing record."""

    @abstractmethod
    def delete(self, memory_id: str) -> bool:
        """Delete a record and report whether it existed."""

    @abstractmethod
    def list_records(self) -> tuple[MemoryRecord, ...]:
        """Return all stored records as an immutable snapshot."""