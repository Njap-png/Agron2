from datetime import datetime, timezone

import pytest

from core.algorithms.retrieval_memory.interfaces import (
    MemoryQuery,
    MemoryRecord,
)
from core.algorithms.retrieval_memory.memory import MemoryManager
from core.algorithms.retrieval_memory.storage import InMemoryMemoryStore


def make_manager():
    return MemoryManager()


def populate_manager(manager):
    manager.remember(
        "Python programming and machine learning",
        metadata={"category": "programming"},
        embedding=[1.0, 0.0, 0.0],
        memory_id="python",
    )
    manager.remember(
        "Cybersecurity network defense",
        metadata={"category": "security"},
        embedding=[0.0, 1.0, 0.0],
        memory_id="security",
    )
    manager.remember(
        "University mathematics and linear algebra",
        metadata={"category": "mathematics"},
        embedding=[0.0, 0.0, 1.0],
        memory_id="math",
    )


def test_manager_creates_default_store():
    manager = make_manager()

    assert isinstance(manager.store, InMemoryMemoryStore)
    assert manager.list_memories() == ()


def test_manager_accepts_custom_store():
    store = InMemoryMemoryStore()

    manager = MemoryManager(store)

    assert manager.store is store


def test_manager_rejects_invalid_store():
    with pytest.raises(TypeError, match="MemoryStore"):
        MemoryManager(object())


def test_remember_creates_memory_with_generated_id():
    manager = make_manager()

    record = manager.remember("Agron learns programming")

    assert isinstance(record, MemoryRecord)
    assert record.memory_id
    assert record.content == "Agron learns programming"
    assert manager.get(record.memory_id) == record


def test_remember_generates_unique_ids():
    manager = make_manager()

    first = manager.remember("First memory")
    second = manager.remember("Second memory")

    assert first.memory_id != second.memory_id


def test_remember_accepts_custom_id_and_metadata():
    manager = make_manager()

    record = manager.remember(
        "Agron project",
        metadata={"category": "project"},
        memory_id="project-001",
    )

    assert record.memory_id == "project-001"
    assert record.metadata["category"] == "project"


def test_remember_accepts_embedding():
    manager = make_manager()

    record = manager.remember(
        "Vector memory",
        embedding=[0.1, 0.2, 0.3],
    )

    assert record.embedding == (0.1, 0.2, 0.3)


def test_remember_rejects_invalid_content():
    manager = make_manager()

    with pytest.raises(ValueError):
        manager.remember("   ")


def test_remember_rejects_duplicate_custom_id():
    manager = make_manager()
    manager.remember("First", memory_id="same")

    with pytest.raises(ValueError, match="already exists"):
        manager.remember("Second", memory_id="same")


def test_get_returns_missing_record_as_none():
    assert make_manager().get("missing") is None


def test_update_replaces_existing_record():
    manager = make_manager()
    original = manager.remember("Original", memory_id="update-me")

    updated = MemoryRecord(
        memory_id=original.memory_id,
        content="Updated content",
        metadata={"version": 2},
        created_at=original.created_at,
        updated_at=datetime.now(timezone.utc),
    )

    manager.update(updated)

    assert manager.get("update-me") == updated


def test_update_rejects_invalid_record():
    with pytest.raises(TypeError, match="MemoryRecord"):
        make_manager().update("invalid")


def test_update_rejects_missing_record():
    manager = make_manager()
    record = MemoryRecord(memory_id="missing", content="Missing")

    with pytest.raises(KeyError):
        manager.update(record)


def test_forget_removes_existing_memory():
    manager = make_manager()
    record = manager.remember("Temporary memory")

    assert manager.forget(record.memory_id) is True
    assert manager.get(record.memory_id) is None


def test_forget_returns_false_for_missing_memory():
    assert make_manager().forget("missing") is False


def test_list_memories_returns_immutable_snapshot():
    manager = make_manager()
    manager.remember("First", memory_id="first")

    snapshot = manager.list_memories()

    manager.remember("Second", memory_id="second")

    assert isinstance(snapshot, tuple)
    assert len(snapshot) == 1
    assert len(manager.list_memories()) == 2


def test_keyword_search():
    manager = make_manager()
    populate_manager(manager)

    results = manager.search(
        MemoryQuery(text="Python programming")
    )

    assert results
    assert results[0].record.memory_id == "python"


def test_vector_search():
    manager = make_manager()
    populate_manager(manager)

    results = manager.search(
        MemoryQuery(embedding=[0.0, 1.0, 0.0])
    )

    assert results
    assert results[0].record.memory_id == "security"


def test_hybrid_search():
    manager = make_manager()
    populate_manager(manager)

    results = manager.search(
        MemoryQuery(
            text="Python programming",
            embedding=[1.0, 0.0, 0.0],
        )
    )

    assert results
    assert results[0].record.memory_id == "python"


def test_search_respects_top_k():
    manager = make_manager()
    populate_manager(manager)

    results = manager.search(
        MemoryQuery(text="programming mathematics cybersecurity", top_k=2)
    )

    assert len(results) <= 2


def test_search_respects_metadata_filters():
    manager = make_manager()
    populate_manager(manager)

    results = manager.search(
        MemoryQuery(
            text="programming cybersecurity mathematics",
            filters={"category": "security"},
        )
    )

    assert results
    assert all(
        result.record.metadata["category"] == "security"
        for result in results
    )


def test_search_rejects_invalid_query():
    with pytest.raises(TypeError, match="MemoryQuery"):
        make_manager().search("invalid")


def test_search_after_forget_does_not_return_deleted_memory():
    manager = make_manager()
    manager.remember("Python programming", memory_id="python")

    manager.forget("python")

    assert manager.search(
        MemoryQuery(text="Python programming")
    ) == ()


def test_search_on_empty_manager_returns_empty_results():
    manager = make_manager()

    assert manager.search(MemoryQuery(text="Agron")) == ()
    assert manager.search(MemoryQuery(embedding=[1.0, 0.0])) == ()
    assert manager.search(
        MemoryQuery(text="Agron", embedding=[1.0, 0.0])
    ) == ()
