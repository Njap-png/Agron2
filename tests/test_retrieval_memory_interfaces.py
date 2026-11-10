from datetime import datetime, timedelta, timezone

import math

import pytest

from core.algorithms.retrieval_memory.interfaces import (
    MemoryQuery,
    MemoryRecord,
    MemoryStore,
    RetrievalResult,
)


def make_record(**overrides):
    values = {
        "memory_id": "memory-001",
        "content": "Agron is an AI research project.",
        "metadata": {"category": "project"},
        "embedding": (0.1, 0.2, 0.3),
    }
    values.update(overrides)
    return MemoryRecord(**values)


def make_query(**overrides):
    values = {"text": "Agron AI", "top_k": 5}
    values.update(overrides)
    return MemoryQuery(**values)


def test_memory_record_creation():
    record = make_record()

    assert record.memory_id == "memory-001"
    assert record.content == "Agron is an AI research project."
    assert record.embedding == (0.1, 0.2, 0.3)
    assert record.metadata["category"] == "project"


def test_memory_record_normalizes_text():
    record = make_record(
        memory_id="  memory-001  ",
        content="  Example memory  ",
    )

    assert record.memory_id == "memory-001"
    assert record.content == "Example memory"


@pytest.mark.parametrize(
    "field,value",
    [
        ("memory_id", ""),
        ("memory_id", " "),
        ("memory_id", None),
        ("memory_id", 123),
        ("content", ""),
        ("content", " "),
        ("content", None),
        ("content", 123),
    ],
)
def test_memory_record_rejects_invalid_text(field, value):
    with pytest.raises((TypeError, ValueError)):
        make_record(**{field: value})


def test_memory_record_default_metadata_is_independent():
    first = MemoryRecord("first", "First memory")
    second = MemoryRecord("second", "Second memory")

    assert first.metadata == {}
    assert second.metadata == {}
    assert first.metadata is not second.metadata


def test_memory_record_rejects_non_mapping_metadata():
    with pytest.raises(TypeError):
        make_record(metadata=["invalid"])


@pytest.mark.parametrize(
    "metadata",
    [
        {1: "invalid"},
        {"": "invalid"},
        {"   ": "invalid"},
    ],
)
def test_memory_record_rejects_invalid_metadata_keys(metadata):
    with pytest.raises(ValueError):
        make_record(metadata=metadata)


def test_memory_record_metadata_is_immutable():
    source = {"category": "project", "tags": ["ai", "research"]}
    record = make_record(metadata=source)

    source["category"] = "changed"
    source["tags"].append("modified")

    assert record.metadata["category"] == "project"
    assert record.metadata["tags"] == ("ai", "research")

    with pytest.raises(TypeError):
        record.metadata["category"] = "changed"

    with pytest.raises(TypeError):
        record.metadata["nested"] = "value"


def test_memory_record_nested_metadata_is_immutable():
    record = make_record(
        metadata={"details": {"source": "dataset"}}
    )

    with pytest.raises(TypeError):
        record.metadata["details"]["source"] = "changed"


def test_memory_record_rejects_unsupported_metadata_values():
    with pytest.raises(TypeError):
        make_record(metadata={"object": object()})


@pytest.mark.parametrize(
    "embedding",
    [
        (0.1, 0.2),
        [0.1, 0.2],
        (1, 2, 3),
    ],
)
def test_memory_record_accepts_valid_embeddings(embedding):
    record = make_record(embedding=embedding)

    assert isinstance(record.embedding, tuple)
    assert len(record.embedding) == len(embedding)


def test_memory_record_accepts_missing_embedding():
    record = make_record(embedding=None)

    assert record.embedding is None


@pytest.mark.parametrize("embedding", [(), []])
def test_memory_record_rejects_empty_embedding(embedding):
    with pytest.raises(ValueError):
        make_record(embedding=embedding)


@pytest.mark.parametrize("embedding", ["invalid", 123, {"x": 1}])
def test_memory_record_rejects_invalid_embedding_type(embedding):
    with pytest.raises(TypeError):
        make_record(embedding=embedding)


@pytest.mark.parametrize(
    "embedding",
    [
        (float("nan"),),
        (float("inf"),),
        (float("-inf"),),
    ],
)
def test_memory_record_rejects_non_finite_embeddings(embedding):
    with pytest.raises(ValueError):
        make_record(embedding=embedding)


def test_memory_record_rejects_boolean_embedding_values():
    with pytest.raises(TypeError):
        make_record(embedding=(True, 0.2))


def test_memory_record_rejects_naive_creation_timestamp():
    with pytest.raises(ValueError):
        make_record(created_at=datetime.now())


def test_memory_record_rejects_invalid_creation_timestamp():
    with pytest.raises(TypeError):
        make_record(created_at="2026-01-01")


def test_memory_record_accepts_timezone_aware_timestamps():
    created = datetime.now(timezone.utc)
    updated = created + timedelta(seconds=1)

    record = make_record(created_at=created, updated_at=updated)

    assert record.created_at == created
    assert record.updated_at == updated


def test_memory_record_rejects_update_before_creation():
    created = datetime.now(timezone.utc)
    updated = created - timedelta(seconds=1)

    with pytest.raises(ValueError):
        make_record(created_at=created, updated_at=updated)


def test_memory_record_is_frozen():
    record = make_record()

    with pytest.raises((AttributeError, TypeError)):
        record.content = "Changed"


def test_memory_query_creation():
    query = make_query()

    assert query.text == "Agron AI"
    assert query.embedding is None
    assert query.top_k == 5
    assert query.min_score is None


def test_memory_query_accepts_embedding_only():
    query = MemoryQuery(embedding=(0.1, 0.2, 0.3))

    assert query.text is None
    assert query.embedding == (0.1, 0.2, 0.3)


def test_memory_query_accepts_text_and_embedding():
    query = MemoryQuery(
        text="Agron AI",
        embedding=(0.1, 0.2),
    )

    assert query.text == "Agron AI"
    assert query.embedding == (0.1, 0.2)


def test_memory_query_rejects_missing_search_input():
    with pytest.raises(ValueError):
        MemoryQuery()


@pytest.mark.parametrize("text", ["", " ", 123])
def test_memory_query_rejects_invalid_text(text):
    with pytest.raises((TypeError, ValueError)):
        make_query(text=text)


@pytest.mark.parametrize("top_k", [0, -1])
def test_memory_query_rejects_non_positive_top_k(top_k):
    with pytest.raises(ValueError):
        make_query(top_k=top_k)


@pytest.mark.parametrize("top_k", [True, 1.5, "5"])
def test_memory_query_rejects_invalid_top_k_type(top_k):
    with pytest.raises(TypeError):
        make_query(top_k=top_k)


def test_memory_query_validates_minimum_score():
    query = make_query(min_score=0.75)

    assert query.min_score == 0.75


@pytest.mark.parametrize(
    "score",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_memory_query_rejects_non_finite_minimum_score(score):
    with pytest.raises(ValueError):
        make_query(min_score=score)


def test_memory_query_rejects_boolean_minimum_score():
    with pytest.raises(TypeError):
        make_query(min_score=True)


def test_memory_query_filters_are_immutable():
    filters = {"category": "project", "tags": ["ai", "python"]}
    query = make_query(filters=filters)

    filters["category"] = "changed"
    filters["tags"].append("modified")

    assert query.filters["category"] == "project"
    assert query.filters["tags"] == ("ai", "python")

    with pytest.raises(TypeError):
        query.filters["category"] = "changed"


def test_memory_query_rejects_invalid_filters():
    with pytest.raises(TypeError):
        make_query(filters=[])


def test_memory_query_is_frozen():
    query = make_query()

    with pytest.raises((AttributeError, TypeError)):
        query.top_k = 10


def test_retrieval_result_creation():
    record = make_record()
    result = RetrievalResult(record=record, score=0.95, rank=1)

    assert result.record is record
    assert result.score == 0.95
    assert result.rank == 1


@pytest.mark.parametrize(
    "score",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_retrieval_result_rejects_non_finite_score(score):
    with pytest.raises(ValueError):
        RetrievalResult(make_record(), score, 1)


def test_retrieval_result_rejects_boolean_score():
    with pytest.raises(TypeError):
        RetrievalResult(make_record(), True, 1)


def test_retrieval_result_rejects_invalid_record():
    with pytest.raises(TypeError):
        RetrievalResult("invalid", 0.5, 1)


@pytest.mark.parametrize("rank", [0, -1])
def test_retrieval_result_rejects_non_positive_rank(rank):
    with pytest.raises(ValueError):
        RetrievalResult(make_record(), 0.5, rank)


@pytest.mark.parametrize("rank", [True, 1.5, "1"])
def test_retrieval_result_rejects_invalid_rank_type(rank):
    with pytest.raises(TypeError):
        RetrievalResult(make_record(), 0.5, rank)


def test_retrieval_result_is_frozen():
    result = RetrievalResult(make_record(), 0.5, 1)

    with pytest.raises((AttributeError, TypeError)):
        result.score = 0.9


def test_memory_store_is_abstract():
    with pytest.raises(TypeError):
        MemoryStore()


def test_memory_store_requires_all_operations():
    class IncompleteStore(MemoryStore):
        def add(self, record):
            pass

    with pytest.raises(TypeError):
        IncompleteStore()
