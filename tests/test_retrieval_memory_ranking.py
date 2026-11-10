import pytest

from core.algorithms.retrieval_memory.interfaces import (
    MemoryRecord,
    RetrievalResult,
)
from core.algorithms.retrieval_memory.ranking import (
    reciprocal_rank_fusion,
)


def result(memory_id, rank=1):
    return RetrievalResult(
        record=MemoryRecord(
            memory_id=memory_id,
            content=f"Memory {memory_id}",
        ),
        score=1.0,
        rank=rank,
    )


def test_empty_rankings_return_empty_tuple():
    assert reciprocal_rank_fusion([]) == ()


def test_single_ranking_preserves_order():
    ranking = [result("first", 1), result("second", 2)]

    fused = reciprocal_rank_fusion([ranking])

    assert [item.record.memory_id for item in fused] == [
        "first",
        "second",
    ]


def test_two_rankings_merge_unique_memories():
    fused = reciprocal_rank_fusion([
        [result("one"), result("two", 2)],
        [result("three"), result("four", 2)],
    ])

    assert {item.record.memory_id for item in fused} == {
        "one", "two", "three", "four",
    }


def test_shared_memories_are_merged():
    fused = reciprocal_rank_fusion([
        [result("shared"), result("keyword", 2)],
        [result("shared"), result("vector", 2)],
    ])

    ids = [item.record.memory_id for item in fused]

    assert len(ids) == len(set(ids))
    assert ids[0] == "shared"


def test_shared_memory_receives_contributions_from_both_rankings():
    fused = reciprocal_rank_fusion([
        [result("shared")],
        [result("shared")],
    ])

    assert fused[0].score == pytest.approx(2 / 61)


def test_custom_weights_change_ranking():
    fused = reciprocal_rank_fusion(
        [
            [result("keyword")],
            [result("vector")],
        ],
        weights=[1.0, 10.0],
    )

    assert fused[0].record.memory_id == "vector"


def test_custom_rrf_constant_changes_score():
    normal = reciprocal_rank_fusion([[result("one")]], rrf_k=60)
    adjusted = reciprocal_rank_fusion([[result("one")]], rrf_k=10)

    assert adjusted[0].score > normal[0].score


def test_top_k_limits_results():
    fused = reciprocal_rank_fusion([
        [result("one"), result("two", 2), result("three", 3)],
    ], top_k=2)

    assert len(fused) == 2


def test_min_score_filters_fused_results():
    fused = reciprocal_rank_fusion(
        [[result("one")]],
        min_score=1.0,
    )

    assert fused == ()


def test_min_score_keeps_qualifying_results():
    fused = reciprocal_rank_fusion(
        [[result("one"), result("two", 2)]],
        min_score=1 / 61.5,
    )

    assert [item.record.memory_id for item in fused] == ["one"]


def test_ranks_are_reassigned_after_fusion():
    fused = reciprocal_rank_fusion([
        [result("one"), result("two", 2)],
        [result("two"), result("three", 2)],
    ])

    assert [item.rank for item in fused] == [1, 2, 3]


def test_equal_scores_preserve_first_seen_order():
    fused = reciprocal_rank_fusion([
        [result("first")],
        [result("second")],
    ])

    assert [item.record.memory_id for item in fused] == [
        "first",
        "second",
    ]


def test_default_weights_are_equal():
    fused = reciprocal_rank_fusion([
        [result("one")],
        [result("two")],
    ])

    assert fused[0].score == pytest.approx(fused[1].score)


def test_weights_must_match_ranking_count():
    with pytest.raises(ValueError, match="match the number"):
        reciprocal_rank_fusion(
            [[result("one")]],
            weights=[1.0, 2.0],
        )


@pytest.mark.parametrize("value", [0, -1])
def test_rrf_constant_must_be_positive(value):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], rrf_k=value)


def test_rrf_constant_rejects_boolean():
    with pytest.raises(TypeError):
        reciprocal_rank_fusion([], rrf_k=True)


@pytest.mark.parametrize("value", [0, -1])
def test_weights_must_be_positive(value):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            [[result("one")]],
            weights=[value],
        )


def test_weights_reject_boolean():
    with pytest.raises(TypeError):
        reciprocal_rank_fusion(
            [[result("one")]],
            weights=[True],
        )


def test_rejects_non_finite_weights():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            [[result("one")]],
            weights=[float("inf")],
        )


def test_rejects_invalid_rankings_container():
    with pytest.raises(TypeError):
        reciprocal_rank_fusion("invalid")


def test_rejects_invalid_individual_ranking():
    with pytest.raises(TypeError):
        reciprocal_rank_fusion(["invalid"])


def test_rejects_invalid_ranking_entry():
    with pytest.raises(TypeError):
        reciprocal_rank_fusion([["invalid"]])


def test_rejects_duplicate_ids_inside_one_ranking():
    with pytest.raises(ValueError, match="duplicate"):
        reciprocal_rank_fusion([
            [result("same"), result("same", 2)],
        ])


def test_top_k_must_be_positive_integer():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[result("one")]], top_k=0)


def test_top_k_rejects_boolean():
    with pytest.raises(TypeError):
        reciprocal_rank_fusion([[result("one")]], top_k=True)


def test_min_score_must_be_finite():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            [[result("one")]],
            min_score=float("nan"),
        )


def test_min_score_rejects_boolean():
    with pytest.raises(TypeError):
        reciprocal_rank_fusion(
            [[result("one")]],
            min_score=True,
        )


def test_weights_must_be_a_sequence():
    with pytest.raises(TypeError):
        reciprocal_rank_fusion(
            [[result("one")]],
            weights=1.0,
        )


def test_returns_immutable_tuple():
    fused = reciprocal_rank_fusion([[result("one")]])

    assert isinstance(fused, tuple)

    with pytest.raises(AttributeError):
        fused.append(result("two"))


def test_does_not_modify_input_rankings():
    first = [result("one"), result("two", 2)]
    second = [result("two"), result("three", 2)]

    first_before = tuple(first)
    second_before = tuple(second)

    reciprocal_rank_fusion([first, second])

    assert tuple(first) == first_before
    assert tuple(second) == second_before
