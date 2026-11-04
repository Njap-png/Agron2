import pytest
import torch
from torch import nn

from core.algorithms.optimizers.sgd import SGDAlgorithm


@pytest.fixture
def model():
    return nn.Linear(4, 2)


def test_builds_real_sgd_optimizer(model):
    optimizer = SGDAlgorithm().build(
        model,
        {
            "learning_rate": 0.01,
            "momentum": 0.9,
            "weight_decay": 0.02,
        },
    )

    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.param_groups[0]["lr"] == 0.01
    assert optimizer.param_groups[0]["momentum"] == 0.9
    assert optimizer.param_groups[0]["weight_decay"] == 0.02


def test_uses_default_configuration(model):
    optimizer = SGDAlgorithm().build(model, {})

    assert optimizer.param_groups[0]["lr"] == 0.01
    assert optimizer.param_groups[0]["momentum"] == 0.9


def test_updates_model_parameters(model):
    optimizer = SGDAlgorithm().build(
        model,
        {"learning_rate": 0.01, "momentum": 0.9},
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


def test_supports_nesterov_momentum(model):
    optimizer = SGDAlgorithm().build(
        model,
        {"momentum": 0.9, "nesterov": True},
    )

    assert optimizer.param_groups[0]["nesterov"] is True


@pytest.mark.parametrize(
    "config",
    [
        {"learning_rate": 0},
        {"learning_rate": -0.1},
        {"weight_decay": -0.1},
        {"momentum": -0.1},
        {"dampening": -0.1},
        {"nesterov": True, "momentum": 0},
        {"nesterov": True, "momentum": 0.9, "dampening": 0.1},
        {"nesterov": "yes"},
    ],
)
def test_rejects_invalid_configuration(model, config):
    with pytest.raises(ValueError):
        SGDAlgorithm().build(model, config)


def test_rejects_invalid_model():
    with pytest.raises(TypeError):
        SGDAlgorithm().build("not a model", {})
