"""Tests for self-supervised contrastive evaluation."""

import pytest
import torch
from torch import nn

from core.learning.representation import RepresentationLearner
from core.learning.contrastive.evaluation import ContrastiveEvaluator


@pytest.fixture
def model():
    torch.manual_seed(42)
    return RepresentationLearner(
        input_dim=4,
        representation_dim=3,
        hidden_dim=8,
    )


@pytest.fixture
def batches():
    torch.manual_seed(123)
    return [
        {
            "first_view": torch.randn(4, 4),
            "second_view": torch.randn(4, 4),
        },
        {
            "first_view": torch.randn(3, 4),
            "second_view": torch.randn(3, 4),
        },
    ]


def test_evaluation_returns_expected_metrics(model, batches):
    result = ContrastiveEvaluator.evaluate(model, batches)

    assert set(result) == {"loss", "samples"}
    assert result["loss"] >= 0
    assert result["samples"] == 7


def test_evaluation_loss_is_sample_weighted(model, batches):
    first_loss = model.contrastive_loss(
        batches[0]["first_view"],
        batches[0]["second_view"],
    ).item()

    second_loss = model.contrastive_loss(
        batches[1]["first_view"],
        batches[1]["second_view"],
    ).item()

    expected = (first_loss * 4 + second_loss * 3) / 7

    result = ContrastiveEvaluator.evaluate(model, batches)

    assert result["loss"] == pytest.approx(expected)


def test_evaluation_does_not_update_parameters(model, batches):
    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    ContrastiveEvaluator.evaluate(model, batches)

    for old, new in zip(before, model.parameters()):
        assert torch.equal(old, new)


def test_evaluation_does_not_create_gradients(model, batches):
    for parameter in model.parameters():
        parameter.grad = None

    ContrastiveEvaluator.evaluate(model, batches)

    assert all(
        parameter.grad is None
        for parameter in model.parameters()
    )


def test_evaluation_preserves_existing_gradients(model, batches):
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)

    before = [
        parameter.grad.clone()
        for parameter in model.parameters()
    ]

    ContrastiveEvaluator.evaluate(model, batches)

    for old, new in zip(before, model.parameters()):
        assert torch.equal(old, new.grad)


def test_evaluation_restores_training_mode(model, batches):
    model.train()

    ContrastiveEvaluator.evaluate(model, batches)

    assert model.training is True


def test_evaluation_restores_evaluation_mode(model, batches):
    model.eval()

    ContrastiveEvaluator.evaluate(model, batches)

    assert model.training is False


def test_evaluation_rejects_non_module_model(batches):
    with pytest.raises(TypeError, match="model"):
        ContrastiveEvaluator.evaluate(object(), batches)


def test_evaluation_rejects_non_iterable_batches(model):
    with pytest.raises(TypeError, match="iterable"):
        ContrastiveEvaluator.evaluate(model, 123)


@pytest.mark.parametrize("invalid_batches", ["invalid", b"invalid", {}])
def test_evaluation_rejects_invalid_batch_containers(
    model, invalid_batches
):
    with pytest.raises(TypeError):
        ContrastiveEvaluator.evaluate(model, invalid_batches)


def test_evaluation_rejects_model_without_parameters():
    class ParameterlessModel(nn.Module):
        def contrastive_loss(self, first, second):
            return torch.tensor(1.0)

    with pytest.raises(ValueError, match="parameters"):
        ContrastiveEvaluator.evaluate(ParameterlessModel(), [])


def test_evaluation_rejects_model_without_contrastive_loss():
    with pytest.raises(TypeError, match="contrastive_loss"):
        ContrastiveEvaluator.evaluate(nn.Linear(4, 4), [])


def test_evaluation_rejects_empty_collection(model):
    with pytest.raises(ValueError, match="empty"):
        ContrastiveEvaluator.evaluate(model, [])


def test_evaluation_rejects_non_mapping_batch(model):
    with pytest.raises(TypeError, match="mapping"):
        ContrastiveEvaluator.evaluate(model, [123])


def test_evaluation_rejects_missing_views(model):
    with pytest.raises(ValueError, match="first_view"):
        ContrastiveEvaluator.evaluate(
            model,
            [{"first_view": torch.randn(4, 4)}],
        )


@pytest.mark.parametrize("key", ["first_view", "second_view"])
def test_evaluation_rejects_non_tensor_views(model, batches, key):
    invalid_batch = dict(batches[0])
    invalid_batch[key] = [1, 2, 3]

    with pytest.raises(TypeError, match=key):
        ContrastiveEvaluator.evaluate(model, [invalid_batch])


def test_evaluation_rejects_integer_views(model, batches):
    invalid_batch = dict(batches[0])
    invalid_batch["first_view"] = torch.ones(4, 4, dtype=torch.long)

    with pytest.raises(TypeError, match="floating-point"):
        ContrastiveEvaluator.evaluate(model, [invalid_batch])


def test_evaluation_rejects_wrong_dimensions(model, batches):
    invalid_batch = dict(batches[0])
    invalid_batch["first_view"] = torch.randn(4, 4, 2)

    with pytest.raises(ValueError, match="shape"):
        ContrastiveEvaluator.evaluate(model, [invalid_batch])


def test_evaluation_rejects_empty_views(model):
    batch = {
        "first_view": torch.empty(0, 4),
        "second_view": torch.empty(0, 4),
    }

    with pytest.raises(ValueError, match="empty"):
        ContrastiveEvaluator.evaluate(model, [batch])


def test_evaluation_rejects_non_finite_views(model, batches):
    invalid_batch = dict(batches[0])
    invalid_batch["first_view"][0, 0] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        ContrastiveEvaluator.evaluate(model, [invalid_batch])


def test_evaluation_rejects_mismatched_shapes(model, batches):
    invalid_batch = dict(batches[0])
    invalid_batch["second_view"] = torch.randn(4, 5)

    with pytest.raises(ValueError, match="identical"):
        ContrastiveEvaluator.evaluate(model, [invalid_batch])


def test_evaluation_rejects_mismatched_dtypes(model, batches):
    invalid_batch = dict(batches[0])
    invalid_batch["second_view"] = (
        invalid_batch["second_view"].double()
    )

    with pytest.raises(ValueError, match="same dtype"):
        ContrastiveEvaluator.evaluate(model, [invalid_batch])


def test_evaluation_rejects_single_example_batch(model):
    batch = {
        "first_view": torch.randn(1, 4),
        "second_view": torch.randn(1, 4),
    }

    with pytest.raises(ValueError, match="at least two"):
        ContrastiveEvaluator.evaluate(model, [batch])


def test_evaluation_rejects_non_scalar_loss():
    class InvalidLossModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def contrastive_loss(self, first, second):
            return self.weight.expand(2)

    model = InvalidLossModel()
    batch = {
        "first_view": torch.randn(2, 4),
        "second_view": torch.randn(2, 4),
    }

    with pytest.raises(ValueError, match="scalar"):
        ContrastiveEvaluator.evaluate(model, [batch])


def test_evaluation_rejects_non_finite_loss():
    class InvalidLossModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def contrastive_loss(self, first, second):
            return self.weight.sum() * float("nan")

    model = InvalidLossModel()
    batch = {
        "first_view": torch.randn(2, 4),
        "second_view": torch.randn(2, 4),
    }

    with pytest.raises(ValueError, match="finite"):
        ContrastiveEvaluator.evaluate(model, [batch])
