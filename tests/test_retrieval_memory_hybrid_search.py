import pytest

from core.algorithms.retrieval_memory.interfaces import (
    MemoryQuery,
    MemoryRecord,
)
from core.algorithms.retrieval_memory.storage import InMemoryMemoryStore
from core.algorithms.retrieval_memory.hybrid_search import HybridRetriever


def make_record(memory_id, content, embedding=None, metadata=None):
    return MemoryRecord(
        memory_id=memory_id,
        content=content,
        embedding=embedding,
        metadata=metadata or {},
    )


def make_retriever(records=(), **kwargs):
    store = InMemoryMemoryStore()

    for record in records:
        store.add(record)

    return HybridRetriever(store, **kwargs)


def test_hybrid_retriever_creation():
    store = InMemoryMemoryStore()
    retriever = HybridRetriever(store)

    assert retriever.store is store


def test_hybrid_retriever_rejects_invalid_store():
    with pytest.raises(TypeError):
        HybridRetriever(object())


@pytest.mark.parametrize(
    "parameter,value,error",
    [
        ("keyword_weight", 0, ValueError),
        ("keyword_weight", -1, ValueError),
        ("keyword_weight", True, TypeError),
        ("keyword_weight", float("inf"), ValueError),
        ("vector_weight", 0, ValueError),
        ("vector_weight", -1, ValueError),
        ("vector_weight", True, TypeError),
        ("vector_weight", float("nan"), ValueError),
        ("rrf_k", 0, ValueError),
        ("rrf_k", -1, ValueError),
        ("rrf_k", True, TypeError),
        ("rrf_k", float("inf"), ValueError),
    ],
)
def test_hybrid_retriever_validates_parameters(parameter, value, error):
    with pytest.raises(error):
        HybridRetriever(
            InMemoryMemoryStore(),
            **{parameter: value},
        )


def test_keyword_only_query_uses_keyword_retrieval():
    retriever = make_retriever([
        make_record("python", "Python programming language"),
        make_record("physics", "Classical physics and mechanics"),
    ])

    results = retriever.search(
        MemoryQuery(text="Python programming")
    )

    assert len(results) == 1
    assert results[0].record.memory_id == "python"


def test_embedding_only_query_uses_vector_retrieval():
    retriever = make_retriever([
        make_record("one", "First memory", (1.0, 0.0)),
        make_record("two", "Second memory", (0.0, 1.0)),
    ])

    results = retriever.search(
        MemoryQuery(embedding=(1.0, 0.0))
    )

    assert results[0].record.memory_id == "one"


def test_combined_query_merges_keyword_and_vector_results():
    retriever = make_retriever([
        make_record(
            "keyword",
            "Python programming",
            (0.0, 1.0),
        ),
        make_record(
            "vector",
            "Unrelated document",
            (1.0, 0.0),
        ),
    ])

    results = retriever.search(
        MemoryQuery(
            text="Python",
            embedding=(1.0, 0.0),
        )
    )

    assert {result.record.memory_id for result in results} == {
        "keyword",
        "vector",
    }


def test_combined_query_does_not_duplicate_records():
    retriever = make_retriever([
        make_record(
            "shared",
            "Python programming",
            (1.0, 0.0),
        ),
    ])

    results = retriever.search(
        MemoryQuery(
            text="Python",
            embedding=(1.0, 0.0),
        )
    )

    assert len(results) == 1
    assert results[0].record.memory_id == "shared"


def test_reciprocal_rank_fusion_prefers_high_ranked_results():
    retriever = make_retriever([
        make_record("first", "Python programming", (1.0, 0.0)),
        make_record("second", "Python development", (0.0, 1.0)),
    ])

    results = retriever.search(
        MemoryQuery(
            text="Python programming",
            embedding=(1.0, 0.0),
        )
    )

    assert results[0].record.memory_id == "first"


def test_custom_keyword_weight_changes_fusion():
    records = [
        make_record("keyword", "Python programming", (0.0, 1.0)),
        make_record("vector", "Unrelated text", (1.0, 0.0)),
    ]

    retriever = make_retriever(
        records,
        keyword_weight=10.0,
        vector_weight=1.0,
    )

    results = retriever.search(
        MemoryQuery(
            text="Python",
            embedding=(1.0, 0.0),
        )
    )

    assert results[0].record.memory_id == "keyword"


def test_custom_vector_weight_changes_fusion():
    records = [
        make_record("keyword", "Python programming", (0.0, 1.0)),
        make_record("vector", "Unrelated text", (1.0, 0.0)),
    ]

    retriever = make_retriever(
        records,
        keyword_weight=1.0,
        vector_weight=100.0,
    )

    results = retriever.search(
        MemoryQuery(
            text="Python",
            embedding=(1.0, 0.0),
        )
    )

    assert results[0].record.memory_id == "vector"


def test_search_respects_top_k():
    retriever = make_retriever([
        make_record("one", "Python one", (1.0, 0.0)),
        make_record("two", "Python two", (0.9, 0.1)),
        make_record("three", "Python three", (0.8, 0.2)),
    ])

    results = retriever.search(
        MemoryQuery(
            text="Python",
            embedding=(1.0, 0.0),
            top_k=2,
        )
    )

    assert len(results) == 2


def test_search_assigns_consecutive_ranks():
    retriever = make_retriever([
        make_record("one", "Python", (1.0, 0.0)),
        make_record("two", "Python", (0.0, 1.0)),
    ])

    results = retriever.search(
        MemoryQuery(
            text="Python",
            embedding=(1.0, 0.0),
        )
    )

    assert [result.rank for result in results] == [1, 2]


def test_search_applies_minimum_fused_score():
    retriever = make_retriever([
        make_record("one", "Python", (1.0, 0.0)),
    ])

    results = retriever.search(
        MemoryQuery(
            text="Python",
            embedding=(1.0, 0.0),
            min_score=1.0,
        )
    )

    assert results == ()


def test_search_returns_empty_for_empty_store():
    retriever = make_retriever()

    assert retriever.search(MemoryQuery(text="Python")) == ()


def test_search_returns_empty_for_unmatched_query():
    retriever = make_retriever([
        make_record("one", "Physics mechanics", (1.0, 0.0)),
    ])

    results = retriever.search(
        MemoryQuery(
            text="unmatched",
            embedding=(-1.0, 0.0),
            min_score=1.0,
        )
    )

    assert results == ()


def test_search_supports_metadata_filters():
    retriever = make_retriever([
        make_record(
            "python",
            "Python programming",
            (1.0, 0.0),
            {"category": "programming"},
        ),
        make_record(
            "security",
            "Python security",
            (1.0, 0.0),
            {"category": "cybersecurity"},
        ),
    ])

    results = retriever.search(
        MemoryQuery(
            text="Python",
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
            "Python course",
            (1.0, 0.0),
            {"details": {"source": "course"}},
        ),
        make_record(
            "dataset",
            "Python dataset",
            (1.0, 0.0),
            {"details": {"source": "dataset"}},
        ),
    ])

    results = retriever.search(
        MemoryQuery(
            text="Python",
            embedding=(1.0, 0.0),
            filters={"details.source": "dataset"},
        )
    )

    assert len(results) == 1
    assert results[0].record.memory_id == "dataset"


def test_search_rejects_invalid_query_type():
    retriever = make_retriever()

    with pytest.raises(TypeError):
        retriever.search("Python")


def test_search_returns_immutable_tuple():
    retriever = make_retriever([
        make_record("one", "Python", (1.0, 0.0)),
    ])

    results = retriever.search(
        MemoryQuery(
            text="Python",
            embedding=(1.0, 0.0),
        )
    )

    assert isinstance(results, tuple)

    with pytest.raises(AttributeError):
        results.append("invalid")


def test_search_preserves_deterministic_order_for_ties():
    retriever = make_retriever([
        make_record("first", "Python", (1.0, 0.0)),
        make_record("second", "Python", (1.0, 0.0)),
    ])

    results = retriever.search(
        MemoryQuery(
            text="Python",
            embedding=(1.0, 0.0),
        )
    )

    assert [result.record.memory_id for result in results] == [
        "first",
        "second",
    ]
