import pytest

from core.algorithms.retrieval_memory.interfaces import (
    MemoryQuery,
    MemoryRecord,
)
from core.algorithms.retrieval_memory.storage import InMemoryMemoryStore
from core.algorithms.retrieval_memory.vector_search import VectorRetriever


def make_record(memory_id, embedding=None, metadata=None):
    return MemoryRecord(
        memory_id=memory_id,
        content=f"Memory {memory_id}",
        embedding=embedding,
        metadata=metadata or {},
    )


def make_retriever(records=()):
    store = InMemoryMemoryStore()

    for record in records:
        store.add(record)

    return VectorRetriever(store)


def test_vector_retriever_creation():
    store = InMemoryMemoryStore()
    retriever = VectorRetriever(store)

    assert retriever.store is store


def test_vector_retriever_rejects_invalid_store():
    with pytest.raises(TypeError):
        VectorRetriever(object())


def test_search_ranks_identical_embedding_first():
    retriever = make_retriever([
        make_record("orthogonal", (0.0, 1.0)),
        make_record("similar", (0.8, 0.6)),
        make_record("identical", (1.0, 0.0)),
    ])

    results = retriever.search(
        MemoryQuery(embedding=(1.0, 0.0))
    )

    assert results[0].record.memory_id == "identical"
    assert results[0].score == pytest.approx(1.0)


def test_search_returns_descending_similarity():
    retriever = make_retriever([
        make_record("low", (0.0, 1.0)),
        make_record("high", (1.0, 0.0)),
        make_record("medium", (0.8, 0.6)),
    ])

    results = retriever.search(
        MemoryQuery(embedding=(1.0, 0.0))
    )

    scores = [result.score for result in results]

    assert scores == sorted(scores, reverse=True)


def test_search_assigns_consecutive_ranks():
    retriever = make_retriever([
        make_record("one", (1.0, 0.0)),
        make_record("two", (0.0, 1.0)),
        make_record("three", (-1.0, 0.0)),
    ])

    results = retriever.search(
        MemoryQuery(embedding=(1.0, 0.0))
    )

    assert [result.rank for result in results] == [1, 2, 3]


def test_search_respects_top_k():
    retriever = make_retriever([
        make_record("one", (1.0, 0.0)),
        make_record("two", (0.8, 0.6)),
        make_record("three", (0.0, 1.0)),
    ])

    results = retriever.search(
        MemoryQuery(embedding=(1.0, 0.0), top_k=2)
    )

    assert len(results) == 2


def test_search_applies_minimum_similarity():
    retriever = make_retriever([
        make_record("high", (1.0, 0.0)),
        make_record("low", (0.0, 1.0)),
    ])

    results = retriever.search(
        MemoryQuery(
            embedding=(1.0, 0.0),
            min_score=0.9,
        )
    )

    assert len(results) == 1
    assert results[0].record.memory_id == "high"


def test_search_includes_negative_similarity_when_allowed():
    retriever = make_retriever([
        make_record("opposite", (-1.0, 0.0)),
        make_record("similar", (1.0, 0.0)),
    ])

    results = retriever.search(
        MemoryQuery(embedding=(1.0, 0.0))
    )

    assert len(results) == 2
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(-1.0)


def test_search_excludes_negative_similarity_with_zero_threshold():
    retriever = make_retriever([
        make_record("opposite", (-1.0, 0.0)),
        make_record("similar", (1.0, 0.0)),
    ])

    results = retriever.search(
        MemoryQuery(
            embedding=(1.0, 0.0),
            min_score=0.0,
        )
    )

    assert len(results) == 1
    assert results[0].record.memory_id == "similar"


def test_search_skips_records_without_embeddings():
    retriever = make_retriever([
        make_record("missing"),
        make_record("available", (1.0, 0.0)),
    ])

    results = retriever.search(
        MemoryQuery(embedding=(1.0, 0.0))
    )

    assert len(results) == 1
    assert results[0].record.memory_id == "available"


def test_search_returns_empty_for_empty_store():
    assert make_retriever().search(
        MemoryQuery(embedding=(1.0, 0.0))
    ) == ()


def test_search_returns_empty_when_no_embeddings_exist():
    retriever = make_retriever([
        make_record("one"),
        make_record("two"),
    ])

    assert retriever.search(
        MemoryQuery(embedding=(1.0, 0.0))
    ) == ()


def test_search_rejects_text_only_query():
    retriever = make_retriever()

    with pytest.raises(ValueError):
        retriever.search(MemoryQuery(text="Agron"))


def test_search_rejects_invalid_query_type():
    retriever = make_retriever()

    with pytest.raises(TypeError):
        retriever.search("Agron")


def test_search_rejects_incompatible_dimensions():
    retriever = make_retriever([
        make_record("one", (1.0, 0.0, 0.0)),
    ])

    with pytest.raises(ValueError, match="same number of dimensions"):
        retriever.search(
            MemoryQuery(embedding=(1.0, 0.0))
        )


def test_search_supports_metadata_filters():
    retriever = make_retriever([
        make_record(
            "python",
            (1.0, 0.0),
            {"category": "programming"},
        ),
        make_record(
            "security",
            (0.9, 0.1),
            {"category": "cybersecurity"},
        ),
    ])

    results = retriever.search(
        MemoryQuery(
            embedding=(1.0, 0.0),
            filters={"category": "cybersecurity"},
        )
    )

    assert len(results) == 1
    assert results[0].record.memory_id == "security"


def test_search_supports_nested_metadata_filters():
    retriever = make_retriever([
        make_record(
            "course",
            (1.0, 0.0),
            {"details": {"source": "course"}},
        ),
        make_record(
            "dataset",
            (0.9, 0.1),
            {"details": {"source": "dataset"}},
        ),
    ])

    results = retriever.search(
        MemoryQuery(
            embedding=(1.0, 0.0),
            filters={"details.source": "dataset"},
        )
    )

    assert len(results) == 1
    assert results[0].record.memory_id == "dataset"


def test_search_returns_empty_for_non_matching_filter():
    retriever = make_retriever([
        make_record(
            "one",
            (1.0, 0.0),
            {"category": "programming"},
        ),
    ])

    results = retriever.search(
        MemoryQuery(
            embedding=(1.0, 0.0),
            filters={"category": "physics"},
        )
    )

    assert results == ()


def test_search_preserves_stable_order_for_equal_scores():
    retriever = make_retriever([
        make_record("first", (1.0, 0.0)),
        make_record("second", (1.0, 0.0)),
    ])

    results = retriever.search(
        MemoryQuery(embedding=(1.0, 0.0))
    )

    assert [result.record.memory_id for result in results] == [
        "first",
        "second",
    ]


def test_search_supports_zero_query_embedding():
    retriever = make_retriever([
        make_record("one", (1.0, 0.0)),
        make_record("two", (0.0, 1.0)),
    ])

    results = retriever.search(
        MemoryQuery(embedding=(0.0, 0.0))
    )

    assert len(results) == 2
    assert all(result.score == 0.0 for result in results)


def test_search_returns_immutable_result_tuple():
    retriever = make_retriever([
        make_record("one", (1.0, 0.0)),
    ])

    results = retriever.search(
        MemoryQuery(embedding=(1.0, 0.0))
    )

    assert isinstance(results, tuple)

    with pytest.raises(AttributeError):
        results.append("invalid")
