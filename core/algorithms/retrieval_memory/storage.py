"""Thread-safe in-memory storage for retrieval and memory records."""

from __future__ import annotations

from threading import RLock

from core.algorithms.retrieval_memory.interfaces import (
    MemoryRecord,
    MemoryStore,
)


class InMemoryMemoryStore(MemoryStore):
    """Store memory records locally without external dependencies."""

    def __init__(self) -> None:
        self._records: dict[str, MemoryRecord] = {}
        self._lock = RLock()

    @staticmethod
    def _validate_record(record: MemoryRecord) -> None:
        if not isinstance(record, MemoryRecord):
            raise TypeError("record must be a MemoryRecord.")

    @staticmethod
    def _validate_memory_id(memory_id: str) -> None:
        if not isinstance(memory_id, str):
            raise TypeError("memory_id must be a string.")

        if not memory_id.strip():
            raise ValueError("memory_id cannot be empty.")

    def add(self, record: MemoryRecord) -> None:
        """Add a new record, rejecting duplicate identifiers."""
        self._validate_record(record)

        with self._lock:
            if record.memory_id in self._records:
                raise ValueError(
                    f"Memory record already exists: {record.memory_id}."
                )

            self._records[record.memory_id] = record

    def get(self, memory_id: str) -> MemoryRecord | None:
        """Return a record by identifier, or None if it does not exist."""
        self._validate_memory_id(memory_id)

        with self._lock:
            return self._records.get(memory_id)

    def update(self, record: MemoryRecord) -> None:
        """Replace an existing record."""
        self._validate_record(record)

        with self._lock:
            if record.memory_id not in self._records:
                raise KeyError(
                    f"Memory record does not exist: {record.memory_id}."
                )

            self._records[record.memory_id] = record

    def delete(self, memory_id: str) -> bool:
        """Delete a record and report whether it existed."""
        self._validate_memory_id(memory_id)

        with self._lock:
            return self._records.pop(memory_id, None) is not None

    def list_records(self) -> tuple[MemoryRecord, ...]:
        """Return an immutable snapshot in insertion order."""
        with self._lock:
            return tuple(self._records.values())

    def __len__(self) -> int:
        """Return the number of stored records."""
        with self._lock:
            return len(self._records)
