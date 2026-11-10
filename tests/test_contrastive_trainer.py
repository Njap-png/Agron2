"""Tests for self-supervised contrastive learning."""

import pytest
import torch
from torch import nn

from core.learning.representation import RepresentationLearner
from core.learning.contrastive.trainer import ContrastiveLearning


@pytest.fixture
def model():
    torch.manual_seed(42)
    return RepresentationLearner(
        input_dim=4,
        representation_dim=3,
        hidden_dim=8,
    )


@pytest.fixture
def batch():
    torch.manual_seed(123)
    return {
        "first_view": torch.randn(4, 4),
        "second_view": torch.randn(4, 4),
    }


@pytest.fixture
def trainer():
    return ContrastiveLearning()


def test_successful_training_step(trainer, model, batch):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    result = trainer.train_step(model, batch, optimizer)

    assert set(result) == {"loss", "samples"}
    assert result["loss"] >= 0
    assert result["samples"] == 4


def test_training_updates_model_parameters(trainer, model, batch):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    trainer.train_step(model, batch, optimizer)

    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, model.parameters())
    )


def test_training_computes_gradients(trainer, model, batch):
    optimizer = torch.optim.Adam(model.parameters())

    trainer.train_step(model, batch, optimizer)

    assert any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        and parameter.grad.abs().sum() > 0
        for parameter in model.parameters()
    )


def test_training_restores_evaluation_mode(trainer, model, batch):
    model.eval()
    optimizer = torch.optim.Adam(model.parameters())

    trainer.train_step(model, batch, optimizer)

    assert model.training is False


def test_training_restores_training_mode(trainer, model, batch):
    model.train()
    optimizer = torch.optim.Adam(model.parameters())

    trainer.train_step(model, batch, optimizer)

    assert model.training is True


def test_training_rejects_non_module_model(trainer, batch):
    optimizer = torch.optim.Adam(
        RepresentationLearner(4).parameters()
    )

    with pytest.raises(TypeError, match="model"):
        trainer.train_step(object(), batch, optimizer)


def test_training_rejects_invalid_optimizer(trainer, model, batch):
    with pytest.raises(TypeError, match="optimizer"):
        trainer.train_step(model, batch, object())


def test_training_rejects_non_dictionary_batch(trainer, model):
    optimizer = torch.optim.Adam(model.parameters())

    with pytest.raises(TypeError, match="batch"):
        trainer.train_step(model, [], optimizer)


def test_training_rejects_missing_views(trainer, model):
    optimizer = torch.optim.Adam(model.parameters())

    with pytest.raises(ValueError, match="first_view"):
        trainer.train_step(
            model,
            {"first_view": torch.randn(4, 4)},
            optimizer,
        )


@pytest.mark.parametrize("key", ["first_view", "second_view"])
def test_training_rejects_non_tensor_views(trainer, model, batch, key):
    optimizer = torch.optim.Adam(model.parameters())
    invalid_batch = dict(batch)
    invalid_batch[key] = [1, 2, 3]

    with pytest.raises(TypeError, match=key):
        trainer.train_step(model, invalid_batch, optimizer)


@pytest.mark.parametrize(
    "invalid_tensor",
    [
        torch.ones(4, 4, dtype=torch.long),
        torch.ones(4, 4, dtype=torch.bool),
        torch.ones(4, 4, dtype=torch.complex64),
    ],
)
def test_training_rejects_invalid_view_dtypes(
    trainer, model, batch, invalid_tensor
):
    optimizer = torch.optim.Adam(model.parameters())
    invalid_batch = dict(batch)
    invalid_batch["first_view"] = invalid_tensor

    with pytest.raises(TypeError, match="floating-point"):
        trainer.train_step(model, invalid_batch, optimizer)


def test_training_rejects_wrong_view_dimensions(trainer, model, batch):
    optimizer = torch.optim.Adam(model.parameters())
    batch["first_view"] = torch.randn(4, 4, 2)

    with pytest.raises(ValueError, match="shape"):
        trainer.train_step(model, batch, optimizer)


def test_training_rejects_empty_views(trainer, model, batch):
    optimizer = torch.optim.Adam(model.parameters())
    batch["first_view"] = torch.empty(0, 4)
    batch["second_view"] = torch.empty(0, 4)

    with pytest.raises(ValueError, match="empty"):
        trainer.train_step(model, batch, optimizer)


def test_training_rejects_non_finite_views(trainer, model, batch):
    optimizer = torch.optim.Adam(model.parameters())
    batch["first_view"][0, 0] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        trainer.train_step(model, batch, optimizer)


def test_training_rejects_mismatched_view_shapes(trainer, model, batch):
    optimizer = torch.optim.Adam(model.parameters())
    batch["second_view"] = torch.randn(4, 5)

    with pytest.raises(ValueError, match="identical"):
        trainer.train_step(model, batch, optimizer)


def test_training_rejects_mismatched_view_dtypes(trainer, model, batch):
    optimizer = torch.optim.Adam(model.parameters())
    batch["second_view"] = batch["second_view"].double()

    with pytest.raises(ValueError, match="same dtype"):
        trainer.train_step(model, batch, optimizer)


def test_training_rejects_single_example_batch(trainer, model):
    optimizer = torch.optim.Adam(model.parameters())
    batch = {
        "first_view": torch.randn(1, 4),
        "second_view": torch.randn(1, 4),
    }

    with pytest.raises(ValueError, match="at least two"):
        trainer.train_step(model, batch, optimizer)


def test_training_rejects_optimizer_without_model_parameters(
    trainer, model, batch
):
    unrelated_model = nn.Linear(4, 4)
    optimizer = torch.optim.Adam(unrelated_model.parameters())

    with pytest.raises(ValueError, match="(?i)optimizer"):
        trainer.train_step(model, batch, optimizer)


def test_training_rejects_model_without_contrastive_loss(batch):
    model = nn.Linear(4, 4)
    optimizer = torch.optim.Adam(model.parameters())

    with pytest.raises(TypeError, match="contrastive_loss"):
        ContrastiveLearning().train_step(model, batch, optimizer)


def test_training_rejects_model_without_parameters(batch):
    class ParameterlessModel(nn.Module):
        def forward(self, inputs):
            return inputs

        def contrastive_loss(self, first, second):
            return first.mean()

    model = ParameterlessModel()
    optimizer = torch.optim.Adam([nn.Parameter(torch.ones(1))])

    with pytest.raises(ValueError, match="parameters"):
        ContrastiveLearning().train_step(model, batch, optimizer)


def test_training_rejects_non_scalar_loss(batch):
    class InvalidLossModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def contrastive_loss(self, first, second):
            return self.weight.expand(2)

    model = InvalidLossModel()
    optimizer = torch.optim.Adam(model.parameters())

    with pytest.raises(ValueError, match="scalar"):
        ContrastiveLearning().train_step(model, batch, optimizer)


def test_training_rejects_non_finite_loss(batch):
    class InvalidLossModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def contrastive_loss(self, first, second):
            return self.weight.sum() * float("nan")

    model = InvalidLossModel()
    optimizer = torch.optim.Adam(model.parameters())

    with pytest.raises(ValueError, match="finite"):
        ContrastiveLearning().train_step(model, batch, optimizer)


def test_training_rejects_loss_without_gradients(batch):
    class DetachedLossModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def contrastive_loss(self, first, second):
            return torch.tensor(1.0)

    model = DetachedLossModel()
    optimizer = torch.optim.Adam(model.parameters())

    with pytest.raises(ValueError, match="gradient"):
        ContrastiveLearning().train_step(model, batch, optimizer)
