import pytest
import torch

from core.architectures.moe.load_balancing import MoELoadBalancingLoss


@pytest.fixture
def loss_function():
    return MoELoadBalancingLoss()


def test_balanced_assignments_with_uniform_probabilities(loss_function):
    probabilities = torch.full((8, 4), 0.25)
    indices = torch.tensor([
        [0], [1], [2], [3],
        [0], [1], [2], [3],
    ])

    loss = loss_function(probabilities, indices)

    assert torch.isclose(loss, torch.tensor(1.0))


def test_imbalanced_assignments_with_matching_probabilities(loss_function):
    probabilities = torch.tensor([
        [0.9, 0.1],
        [0.9, 0.1],
        [0.9, 0.1],
        [0.9, 0.1],
    ])

    indices = torch.tensor([
        [0], [0], [0], [0],
    ])

    loss = loss_function(probabilities, indices)

    assert torch.isclose(loss, torch.tensor(1.8))


def test_balanced_top_two_assignments(loss_function):
    probabilities = torch.full((8, 4), 0.25)

    indices = torch.tensor([
        [0, 1], [0, 1],
        [1, 2], [1, 2],
        [2, 3], [2, 3],
        [3, 0], [3, 0],
    ])

    loss = loss_function(probabilities, indices)

    assert torch.isclose(loss, torch.tensor(1.0))


def test_supports_three_dimensional_inputs(loss_function):
    probabilities = torch.full((2, 4, 4), 0.25)

    indices = torch.tensor([
        [[0], [1], [2], [3]],
        [[0], [1], [2], [3]],
    ])

    loss = loss_function(probabilities, indices)

    assert loss.ndim == 0
    assert torch.isclose(loss, torch.tensor(1.0))


def test_loss_propagates_gradients(loss_function):
    logits = torch.randn(2, 5, 4, requires_grad=True)
    probabilities = torch.softmax(logits, dim=-1)

    indices = torch.tensor([
        [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]],
        [[1, 3], [0, 2], [1, 3], [2, 0], [3, 1]],
    ])

    loss = loss_function(probabilities, indices)
    loss.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad) > 0


@pytest.mark.parametrize("value", [None, "invalid", 123])
def test_rejects_non_tensor_probabilities(loss_function, value):
    with pytest.raises(TypeError):
        loss_function(value, torch.tensor([[0]]))


@pytest.mark.parametrize("value", [None, "invalid", 123])
def test_rejects_non_tensor_indices(loss_function, value):
    with pytest.raises(TypeError):
        loss_function(torch.tensor([[1.0, 0.0]]), value)


@pytest.mark.parametrize("shape", [(4,), (2, 3, 4, 5)])
def test_rejects_invalid_probability_dimensions(loss_function, shape):
    with pytest.raises(ValueError):
        loss_function(
            torch.ones(shape),
            torch.zeros(shape[:-1] + (1,), dtype=torch.long),
        )


def test_rejects_mismatched_dimensions(loss_function):
    with pytest.raises(ValueError):
        loss_function(
            torch.ones(4, 3),
            torch.zeros(2, 1, dtype=torch.long),
        )


def test_rejects_integer_probabilities(loss_function):
    with pytest.raises(TypeError):
        loss_function(
            torch.ones(4, 3, dtype=torch.long),
            torch.zeros(4, 1, dtype=torch.long),
        )


def test_rejects_invalid_index_dtype(loss_function):
    with pytest.raises(TypeError):
        loss_function(
            torch.ones(4, 3),
            torch.zeros(4, 1, dtype=torch.float32),
        )


@pytest.mark.parametrize("index", [-1, 4])
def test_rejects_out_of_range_expert_indices(loss_function, index):
    with pytest.raises(ValueError):
        loss_function(
            torch.ones(4, 4),
            torch.full((4, 1), index),
        )


def test_rejects_empty_indices(loss_function):
    with pytest.raises(ValueError):
        loss_function(
            torch.ones(4, 3),
            torch.empty((4, 0), dtype=torch.long),
        )


def test_rejects_empty_probabilities(loss_function):
    with pytest.raises(ValueError):
        loss_function(
            torch.empty((0, 3)),
            torch.empty((0, 1), dtype=torch.long),
        )


def test_rejects_mismatched_token_shapes(loss_function):
    with pytest.raises(ValueError):
        loss_function(
            torch.ones(4, 3),
            torch.zeros(5, 1, dtype=torch.long),
        )
