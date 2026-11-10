import pytest

from core.algorithms.retrieval_memory.interfaces import (
    MemoryQuery,
    MemoryRecord,
)
from core.algorithms.retrieval_memory.keyword_search import KeywordRetriever
from core.algorithms.retrieval_memory.storage import InMemoryMemoryStore


def make_record(memory_id, content, metadata=None):
    return MemoryRecord(
        memory_id=memory_id,
        content=content,
        metadata=metadata or {},
    )


def make_retriever(records=(), **kwargs):
    store = InMemoryMemoryStore()

    for record in records:
        store.add(record)

    return KeywordRetriever(store, **kwargs)


def test_tokenize_normalizes_case():
    assert KeywordRetriever.tokenize("Agron AGRON agron") == (
        "agron", "agron", "agron"
    )


def test_tokenize_extracts_words():
    assert KeywordRetriever.tokenize(
        "Python, C++ and AI!"
    ) == ("python", "c", "and", "ai")


def test_tokenize_supports_unicode():
    assert KeywordRetriever.tokenize("Agron café") == (
        "agron", "café"
    )


def test_tokenize_rejects_non_string():
    with pytest.raises(TypeError):
        KeywordRetriever.tokenize(123)


def test_retriever_creation():
    store = InMemoryMemoryStore()
    retriever = KeywordRetriever(store)

    assert retriever.store is store
    assert retriever.k1 == 1.5
    assert retriever.b == 0.75


def test_retriever_rejects_invalid_store():
    with pytest.raises(TypeError):
        KeywordRetriever(object())


@pytest.mark.parametrize("k1", [0, -1])
def test_retriever_rejects_non_positive_k1(k1):
    with pytest.raises(ValueError):
        KeywordRetriever(InMemoryMemoryStore(), k1=k1)


@pytest.mark.parametrize("b", [-0.1, 1.1])
def test_retriever_rejects_out_of_range_b(b):
    with pytest.raises(ValueError):
        KeywordRetriever(InMemoryMemoryStore(), b=b)


@pytest.mark.parametrize("parameter", ["k1", "b"])
@pytest.mark.parametrize("value", [True, "1.0", None])
def test_retriever_rejects_invalid_parameter_types(parameter, value):
    with pytest.raises(TypeError):
        KeywordRetriever(
            InMemoryMemoryStore(),
            **{parameter: value},
        )


@pytest.mark.parametrize("parameter", ["k1", "b"])
@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_retriever_rejects_non_finite_parameters(parameter, value):
    with pytest.raises(ValueError):
        KeywordRetriever(
            InMemoryMemoryStore(),
            **{parameter: value},
        )


def test_search_returns_relevant_records():
    records = [
        make_record("python", "Python programming language"),
        make_record("security", "Network security and defense"),
        make_record("ai", "Agron artificial intelligence project"),
    ]
    retriever = make_retriever(records)

    results = retriever.search(MemoryQuery(text="Python programming"))

    assert len(results) == 1
    assert results[0].record.memory_id == "python"
    assert results[0].score > 0
    assert results[0].rank == 1


def test_search_ranks_exact_query_match_first():
    records = [
        make_record("first", "Python is useful"),
        make_record("second", "Python Python Python programming"),
        make_record("third", "JavaScript is useful"),
    ]
    retriever = make_retriever(records)

    results = retriever.search(MemoryQuery(text="Python"))

    assert results[0].record.memory_id == "second"
    assert results[0].score > results[1].score


def test_search_is_case_insensitive():
    retriever = make_retriever([
        make_record("first", "PYTHON programming"),
    ])

    results = retriever.search(MemoryQuery(text="python"))

    assert len(results) == 1


def test_search_respects_top_k():
    retriever = make_retriever([
        make_record("one", "Python programming"),
        make_record("two", "Python development"),
        make_record("three", "Python language"),
    ])

    results = retriever.search(
        MemoryQuery(text="Python", top_k=2)
    )

    assert len(results) == 2
    assert [result.rank for result in results] == [1, 2]


def test_search_returns_descending_scores():
    retriever = make_retriever([
        make_record("one", "Python"),
        make_record("two", "Python Python programming"),
        make_record("three", "Python Python Python"),
    ])

    results = retriever.search(MemoryQuery(text="Python"))

    scores = [result.score for result in results]

    assert scores == sorted(scores, reverse=True)


def test_search_ranks_equal_scores_stably():
    retriever = make_retriever([
        make_record("first", "Python programming"),
        make_record("second", "Python programming"),
    ])

    results = retriever.search(MemoryQuery(text="Python"))

    assert [result.record.memory_id for result in results] == [
        "first", "second"
    ]


def test_search_assigns_consecutive_ranks():
    retriever = make_retriever([
        make_record("one", "Python programming"),
        make_record("two", "Python development"),
        make_record("three", "Python language"),
    ])

    results = retriever.search(MemoryQuery(text="Python"))

    assert [result.rank for result in results] == [
        1, 2, 3
    ]


def test_search_applies_minimum_score():
    retriever = make_retriever([
        make_record("one", "Python programming"),
        make_record("two", "Python"),
    ])

    all_results = retriever.search(MemoryQuery(text="Python"))
    threshold = max(result.score for result in all_results)

    results = retriever.search(
        MemoryQuery(text="Python", min_score=threshold)
    )

    assert all(result.score >= threshold for result in results)


def test_search_returns_empty_for_unmatched_text():
    retriever = make_retriever([
        make_record("one", "Python programming"),
    ])

    assert retriever.search(
        MemoryQuery(text="quantum physics")
    ) == ()


def test_search_returns_empty_for_empty_store():
    retriever = make_retriever()

    assert retriever.search(MemoryQuery(text="Python")) == ()


def test_search_returns_empty_for_punctuation_only_query():
    retriever = make_retriever([
        make_record("one", "Python programming"),
    ])

    assert retriever.search(MemoryQuery(text="!!!")) == ()


def test_search_rejects_non_query_input():
    retriever = make_retriever()

    with pytest.raises(TypeError):
        retriever.search("Python")


def test_search_rejects_embedding_only_query():
    retriever = make_retriever()

    query = MemoryQuery(embedding=(0.1, 0.2))

    with pytest.raises(ValueError):
        retriever.search(query)


def test_search_supports_metadata_filters():
    retriever = make_retriever([
        make_record(
            "python",
            "Python programming",
            {"category": "programming"},
        ),
        make_record(
            "security",
            "Python security",
            {"category": "cybersecurity"},
        ),
    ])

    results = retriever.search(
        MemoryQuery(
            text="Python",
            filters={"category": "cybersecurity"},
        )
    )

    assert len(results) == 1
    assert results[0].record.memory_id == "security"


def test_search_supports_nested_metadata_filters():
    retriever = make_retriever([
        make_record(
            "one",
            "Python programming",
            {"details": {"source": "course"}},
        ),
        make_record(
            "two",
            "Python programming",
            {"details": {"source": "dataset"}},
        ),
    ])

    results = retriever.search(
        MemoryQuery(
            text="Python",
            filters={"details.source": "dataset"},
        )
    )

    assert len(results) == 1
    assert results[0].record.memory_id == "two"


def test_search_returns_empty_for_non_matching_filter():
    retriever = make_retriever([
        make_record("one", "Python programming", {"category": "code"}),
    ])

    results = retriever.search(
        MemoryQuery(
            text="Python",
            filters={"category": "physics"},
        )
    )

    assert results == ()


def test_search_combines_multiple_filters():
    retriever = make_retriever([
        make_record(
            "one",
            "Python programming",
            {"category": "code", "level": "beginner"},
        ),
        make_record(
            "two",
            "Python programming",
            {"category": "code", "level": "advanced"},
        ),
    ])

    results = retriever.search(
        MemoryQuery(
            text="Python",
            filters={
                "category": "code",
                "level": "advanced",
            },
        )
    )

    assert len(results) == 1
    assert results[0].record.memory_id == "two"


def test_search_handles_empty_documents():
    retriever = make_retriever([
        make_record("empty", "!!!"),
        make_record("python", "Python programming"),
    ])

    results = retriever.search(MemoryQuery(text="Python"))

    assert len(results) == 1
    assert results[0].record.memory_id == "python"


def test_search_handles_all_empty_documents():
    retriever = make_retriever([
        make_record("one", "!!!"),
        make_record("two", "..."),
    ])

    assert retriever.search(MemoryQuery(text="Python")) == ()


def test_search_does_not_require_embeddings():
    retriever = make_retriever([
        make_record("one", "Agron uses local keyword retrieval"),
    ])

    results = retriever.search(MemoryQuery(text="Agron"))

    assert len(results) == 1
    assert results[0].record.embedding is None


def test_bm25_scores_are_non_negative():
    retriever = make_retriever([
        make_record("one", "Python programming"),
        make_record("two", "Python programming language"),
    ])

    results = retriever.search(MemoryQuery(text="Python programming"))

    assert all(result.score >= 0 for result in results)
