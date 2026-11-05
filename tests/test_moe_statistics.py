import pytest
import torch

from core.architectures.moe.statistics import MoEExpertStatistics


@pytest.fixture
def statistics():
    return MoEExpertStatistics()


def test_returns_all_expected_statistics(statistics):
    probabilities = torch.full((8, 4), 0.25)
    indices = torch.tensor([
        [0], [1], [2], [3],
        [0], [1], [2], [3],
    ])

    result = statistics(probabilities, indices)

    assert set(result) == {
        "assignment_counts",
        "assignment_fraction",
        "mean_probability",
        "unused_experts",
        "utilization_entropy",
    }


def test_counts_balanced_assignments(statistics):
    probabilities = torch.full((8, 4), 0.25)
    indices = torch.tensor([
        [0], [1], [2], [3],
        [0], [1], [2], [3],
    ])

    result = statistics(probabilities, indices)

    assert torch.equal(
        result["assignment_counts"],
        torch.tensor([2, 2, 2, 2]),
    )


def test_assignment_fractions_sum_to_one(statistics):
    probabilities = torch.full((8, 4), 0.25)
    indices = torch.tensor([
        [0], [1], [2], [3],
        [0], [1], [2], [3],
    ])

    result = statistics(probabilities, indices)

    assert torch.isclose(
        result["assignment_fraction"].sum(),
        torch.tensor(1.0),
    )


def test_balanced_utilization_has_maximum_entropy(statistics):
    probabilities = torch.full((8, 4), 0.25)
    indices = torch.tensor([
        [0], [1], [2], [3],
        [0], [1], [2], [3],
    ])

    result = statistics(probabilities, indices)

    assert torch.isclose(
        result["utilization_entropy"],
        torch.tensor(1.0),
    )


def test_collapsed_utilization_has_zero_entropy(statistics):
    probabilities = torch.tensor([
        [0.7, 0.1, 0.1, 0.1],
        [0.7, 0.1, 0.1, 0.1],
        [0.7, 0.1, 0.1, 0.1],
        [0.7, 0.1, 0.1, 0.1],
    ])

    indices = torch.tensor([[0], [0], [0], [0]])

    result = statistics(probabilities, indices)

    assert torch.isclose(
        result["utilization_entropy"],
        torch.tensor(0.0),
    )


def test_identifies_unused_experts(statistics):
    probabilities = torch.full((4, 4), 0.25)
    indices = torch.tensor([[0], [0], [1], [1]])

    result = statistics(probabilities, indices)

    assert torch.equal(
        result["unused_experts"],
        torch.tensor([2, 3]),
    )


def test_supports_top_two_assignments(statistics):
    probabilities = torch.full((4, 4), 0.25)
    indices = torch.tensor([
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],
    ])

    result = statistics(probabilities, indices)

    assert torch.equal(
        result["assignment_counts"],
        torch.tensor([2, 2, 2, 2]),
    )


def test_supports_three_dimensional_inputs(statistics):
    probabilities = torch.full((2, 4, 4), 0.25)

    indices = torch.tensor([
        [[0], [1], [2], [3]],
        [[0], [1], [2], [3]],
    ])

    result = statistics(probabilities, indices)

    assert torch.equal(
        result["assignment_counts"],
        torch.tensor([2, 2, 2, 2]),
    )


def test_returns_mean_router_probabilities(statistics):
    probabilities = torch.tensor([
        [0.7, 0.1, 0.1, 0.1],
        [0.3, 0.3, 0.2, 0.2],
    ])

    indices = torch.tensor([[0], [1]])

    result = statistics(probabilities, indices)

    expected = torch.tensor([0.5, 0.2, 0.15, 0.15])

    assert torch.allclose(result["mean_probability"], expected)


def test_supports_single_expert(statistics):
    probabilities = torch.ones(4, 1)
    indices = torch.zeros(4, 1, dtype=torch.long)

    result = statistics(probabilities, indices)

    assert result["assignment_counts"].tolist() == [4]
    assert result["unused_experts"].numel() == 0
    assert torch.isclose(
        result["utilization_entropy"],
        torch.tensor(1.0),
    )


@pytest.mark.parametrize("value", [None, "invalid", 123])
def test_rejects_non_tensor_probabilities(statistics, value):
    with pytest.raises(TypeError):
        statistics(value, torch.tensor([[0]]))


@pytest.mark.parametrize("value", [None, "invalid", 123])
def test_rejects_non_tensor_indices(statistics, value):
    with pytest.raises(TypeError):
        statistics(torch.tensor([[1.0, 0.0]]), value)


def test_rejects_integer_probabilities(statistics):
    with pytest.raises(TypeError):
        statistics(
            torch.ones(4, 3, dtype=torch.long),
            torch.zeros(4, 1, dtype=torch.long),
        )


def test_rejects_invalid_index_dtype(statistics):
    with pytest.raises(TypeError):
        statistics(
            torch.ones(4, 3),
            torch.zeros(4, 1, dtype=torch.float32),
        )


def test_rejects_invalid_probability_dimensions(statistics):
    with pytest.raises(ValueError):
        statistics(
            torch.ones(4),
            torch.zeros(4, dtype=torch.long),
        )


def test_rejects_mismatched_token_dimensions(statistics):
    with pytest.raises(ValueError):
        statistics(
            torch.ones(4, 3),
            torch.zeros(5, 1, dtype=torch.long),
        )


@pytest.mark.parametrize("index", [-1, 4])
def test_rejects_invalid_expert_indices(statistics, index):
    with pytest.raises(ValueError):
        statistics(
            torch.ones(4, 4),
            torch.full((4, 1), index),
        )


def test_rejects_empty_probabilities(statistics):
    with pytest.raises(ValueError):
        statistics(
            torch.empty(0, 4),
            torch.empty(0, 1, dtype=torch.long),
        )


def test_rejects_empty_expert_selections(statistics):
    with pytest.raises(ValueError):
        statistics(
            torch.ones(4, 4),
            torch.empty(4, 0, dtype=torch.long),
        )
