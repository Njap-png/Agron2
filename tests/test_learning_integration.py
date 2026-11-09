import torch
import pytest
from torch import nn

from core.learning_initialization import (
    initialize_builtin_learning_algorithms,
)
from core.learning_registry import LearningAlgorithmRegistry


class TinyLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 8)
        self.output = nn.Linear(8, 16)

    def forward(self, input_ids):
        return self.output(self.embedding(input_ids))


@pytest.fixture
def registry():
    return initialize_builtin_learning_algorithms(
        LearningAlgorithmRegistry()
    )


@pytest.fixture
def batch():
    tokens = torch.tensor([
        [1, 2, 3, 4, 5],
        [2, 3, 4, 5, 6],
    ])

    return {
        "input_ids": tokens,
        "labels": tokens.clone(),
    }


def test_supervised_is_registered(registry):
    assert registry.is_registered("supervised")


def test_registry_lists_supervised(registry):
    assert registry.list_algorithms() == [
        "a2c",
        "ddpg",
        "dqn",
        "ppo",
        "q_learning",
        "reinforce",
        "sac",
        "sarsa",
        "self_supervised",
        "supervised",
        "td3",
    ]


def test_registry_builds_supervised(registry):
    algorithm = registry.build_algorithm("supervised")

    assert algorithm.learning_algorithm_name == "supervised"


def test_registry_executes_training_step(registry, batch):
    model = TinyLanguageModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    result = registry.run_step(
        "supervised",
        model,
        batch,
        optimizer,
    )

    assert result["loss"] > 0
    assert result["tokens"] == 8.0


def test_registry_training_step_updates_parameters(registry, batch):
    model = TinyLanguageModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    registry.run_step("supervised", model, batch, optimizer)

    assert any(
        not torch.equal(before[name], parameter.detach())
        for name, parameter in model.named_parameters()
    )


def test_initialization_is_idempotent():
    registry = LearningAlgorithmRegistry()

    initialize_builtin_learning_algorithms(registry)
    initialize_builtin_learning_algorithms(registry)

    assert registry.list_algorithms() == [
        "a2c",
        "ddpg",
        "dqn",
        "ppo",
        "q_learning",
        "reinforce",
        "sac",
        "sarsa",
        "self_supervised",
        "supervised",
        "td3",
    ]


def test_unknown_learning_algorithm_is_rejected(registry):
    with pytest.raises(KeyError):
        registry.build_algorithm("unknown")


def test_invalid_model_is_rejected(registry, batch):
    optimizer = torch.optim.SGD(
        [nn.Parameter(torch.tensor(1.0))],
        lr=0.01,
    )

    with pytest.raises(TypeError):
        registry.run_step("supervised", object(), batch, optimizer)
