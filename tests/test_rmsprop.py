import pytest
import torch
from torch import nn

from core.algorithms.optimizers.rmsprop import RMSpropAlgorithm


@pytest.fixture
def model():
    return nn.Linear(4, 2)


def test_builds_real_rmsprop_optimizer(model):
    optimizer = RMSpropAlgorithm().build(
        model,
        {
            "learning_rate": 0.002,
            "alpha": 0.95,
            "momentum": 0.5,
            "weight_decay": 0.01,
        },
    )

    assert isinstance(optimizer, torch.optim.RMSprop)
    group = optimizer.param_groups[0]
    assert group["lr"] == 0.002
    assert group["alpha"] == 0.95
    assert group["momentum"] == 0.5
    assert group["weight_decay"] == 0.01


def test_uses_default_configuration(model):
    optimizer = RMSpropAlgorithm().build(model, {})

    group = optimizer.param_groups[0]
    assert group["lr"] == 0.001
    assert group["alpha"] == 0.99
    assert group["momentum"] == 0.0


def test_updates_model_parameters(model):
    optimizer = RMSpropAlgorithm().build(
        model,
        {"learning_rate": 0.01},
    )

    original = [p.detach().clone() for p in model.parameters()]

    loss = nn.functional.mse_loss(
        model(torch.randn(8, 4)),
        torch.randn(8, 2),
    )
    loss.backward()
    optimizer.step()

    assert any(
        not torch.equal(before, after)
        for before, after in zip(original, model.parameters())
    )


def test_supports_centered_mode(model):
    optimizer = RMSpropAlgorithm().build(
        model,
        {"centered": True},
    )

    assert optimizer.param_groups[0]["centered"] is True


@pytest.mark.parametrize(
    "config",
    [
        {"learning_rate": 0},
        {"learning_rate": -0.1},
        {"weight_decay": -0.1},
        {"alpha": -0.1},
        {"alpha": 1.0},
        {"epsilon": 0},
        {"momentum": -0.1},
        {"centered": "yes"},
    ],
)
def test_rejects_invalid_configuration(model, config):
    with pytest.raises(ValueError):
        RMSpropAlgorithm().build(model, config)


def test_rejects_invalid_model():
    with pytest.raises(TypeError):
        RMSpropAlgorithm().build("not a model", {})
