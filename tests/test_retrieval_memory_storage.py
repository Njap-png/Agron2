from concurrent.futures import ThreadPoolExecutor

import pytest

from core.algorithms.retrieval_memory.interfaces import MemoryRecord
from core.algorithms.retrieval_memory.storage import InMemoryMemoryStore


def make_record(memory_id="memory-001", content="Agron memory"):
    return MemoryRecord(
        memory_id=memory_id,
        content=content,
        metadata={"category": "project"},
    )


def make_store():
    return InMemoryMemoryStore()


def test_store_starts_empty():
    store = make_store()

    assert len(store) == 0
    assert store.list_records() == ()


def test_add_and_get_record():
    store = make_store()
    record = make_record()

    store.add(record)

    assert store.get(record.memory_id) == record
    assert len(store) == 1


def test_add_rejects_duplicate_identifier():
    store = make_store()
    store.add(make_record())

    with pytest.raises(ValueError, match="already exists"):
        store.add(make_record(content="Duplicate"))

    assert len(store) == 1


def test_add_rejects_invalid_record():
    store = make_store()

    with pytest.raises(TypeError):
        store.add("invalid")


def test_get_returns_none_for_missing_record():
    store = make_store()

    assert store.get("missing") is None


@pytest.mark.parametrize("memory_id", ["", "   "])
def test_get_rejects_empty_identifier(memory_id):
    with pytest.raises(ValueError):
        make_store().get(memory_id)


@pytest.mark.parametrize("memory_id", [None, 123, True])
def test_get_rejects_invalid_identifier_type(memory_id):
    with pytest.raises(TypeError):
        make_store().get(memory_id)


def test_update_replaces_existing_record():
    store = make_store()
    original = make_record()
    updated = make_record(content="Updated Agron memory")

    store.add(original)
    store.update(updated)

    assert store.get(original.memory_id) == updated
    assert len(store) == 1


def test_update_rejects_missing_record():
    store = make_store()

    with pytest.raises(KeyError, match="does not exist"):
        store.update(make_record())


def test_update_rejects_invalid_record():
    store = make_store()

    with pytest.raises(TypeError):
        store.update("invalid")


def test_delete_existing_record():
    store = make_store()
    record = make_record()
    store.add(record)

    assert store.delete(record.memory_id) is True
    assert store.get(record.memory_id) is None
    assert len(store) == 0


def test_delete_missing_record_returns_false():
    assert make_store().delete("missing") is False


def test_delete_rejects_invalid_identifier():
    with pytest.raises(TypeError):
        make_store().delete(123)


def test_delete_rejects_empty_identifier():
    with pytest.raises(ValueError):
        make_store().delete(" ")


def test_list_records_returns_all_records():
    store = make_store()
    first = make_record("first")
    second = make_record("second")

    store.add(first)
    store.add(second)

    assert store.list_records() == (first, second)


def test_list_records_returns_immutable_snapshot():
    store = make_store()
    first = make_record("first")
    store.add(first)

    snapshot = store.list_records()
    store.add(make_record("second"))

    assert snapshot == (first,)
    assert len(store.list_records()) == 2

    with pytest.raises(AttributeError):
        snapshot.append(make_record("third"))


def test_store_preserves_record_metadata_immutability():
    store = make_store()
    record = make_record()
    store.add(record)

    retrieved = store.get(record.memory_id)

    with pytest.raises(TypeError):
        retrieved.metadata["category"] = "changed"


def test_store_keeps_insertion_order():
    store = make_store()
    records = [make_record(str(index)) for index in range(5)]

    for record in records:
        store.add(record)

    assert store.list_records() == tuple(records)


def test_deleted_identifier_can_be_added_again():
    store = make_store()
    record = make_record()

    store.add(record)
    assert store.delete(record.memory_id) is True

    replacement = make_record(content="Replacement")
    store.add(replacement)

    assert store.get(record.memory_id) == replacement


def test_concurrent_additions_preserve_all_records():
    store = make_store()
    records = [
        make_record(f"memory-{index}")
        for index in range(100)
    ]

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(store.add, records))

    assert len(store) == 100
    assert len(store.list_records()) == 100
    assert {
        record.memory_id for record in store.list_records()
    } == {
        record.memory_id for record in records
    }


def test_concurrent_duplicate_additions_allow_only_one_success():
    store = make_store()
    records = [
        make_record(content=f"version-{index}")
        for index in range(20)
    ]

    def attempt_add(record):
        try:
            store.add(record)
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=8) as executor:
        outcomes = list(executor.map(attempt_add, records))

    assert sum(outcomes) == 1
    assert len(store) == 1
