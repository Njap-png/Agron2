import pytest
import torch
from torch import nn

from core.algorithms.optimizers.adamw import AdamWAlgorithm


@pytest.fixture
def model():
    return nn.Linear(4, 2)


def test_builds_real_adamw_optimizer(model):
    optimizer = AdamWAlgorithm().build(
        model,
        {"learning_rate": 0.001, "weight_decay": 0.05},
    )

    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.param_groups[0]["lr"] == 0.001
    assert optimizer.param_groups[0]["weight_decay"] == 0.05


def test_uses_default_configuration(model):
    optimizer = AdamWAlgorithm().build(model, {})

    assert optimizer.param_groups[0]["lr"] == 0.0003
    assert optimizer.param_groups[0]["weight_decay"] == 0.1


def test_updates_model_parameters(model):
    optimizer = AdamWAlgorithm().build(
        model,
        {"learning_rate": 0.01},
    )

    original_parameters = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    inputs = torch.randn(8, 4)
    targets = torch.randn(8, 2)

    loss = nn.functional.mse_loss(model(inputs), targets)
    loss.backward()
    optimizer.step()

    assert any(
        not torch.equal(original, updated)
        for original, updated in zip(
            original_parameters,
            model.parameters(),
        )
    )


@pytest.mark.parametrize(
    "config",
    [
        {"learning_rate": -0.1},
        {"learning_rate": 0},
        {"weight_decay": -0.1},
        {"betas": (1.0, 0.9)},
        {"betas": (0.9,)},
        {"epsilon": 0},
    ],
)
def test_rejects_invalid_configuration(model, config):
    with pytest.raises(ValueError):
        AdamWAlgorithm().build(model, config)


def test_rejects_invalid_model():
    with pytest.raises(TypeError):
        AdamWAlgorithm().build("not a model", {})
