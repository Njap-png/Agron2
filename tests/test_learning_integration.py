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
        "behavior_cloning",
        "contrastive_learning",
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
        "behavior_cloning",
        "contrastive_learning",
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

class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)

    def forward(self, observations):
        return self.linear(observations)


@pytest.fixture
def imitation_batch():
    return {
        "observations": torch.tensor(
            [[1.0, 0.0], [0.0, 1.0]],
            dtype=torch.float32,
        ),
        "actions": torch.tensor([0, 1], dtype=torch.long),
    }


def test_behavior_cloning_is_registered(registry):
    assert registry.is_registered("behavior_cloning")


def test_registry_builds_behavior_cloning(registry):
    algorithm = registry.build_algorithm("behavior_cloning")

    assert algorithm.learning_algorithm_name == "behavior_cloning"


def test_registry_executes_behavior_cloning_step(registry, imitation_batch):
    model = TinyPolicy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    result = registry.run_step(
        "behavior_cloning",
        model,
        imitation_batch,
        optimizer,
    )

    assert result["loss"] >= 0.0
    assert 0.0 <= result["accuracy"] <= 1.0
    assert result["samples"] == 2.0


def test_registry_behavior_cloning_step_updates_parameters(
    registry,
    imitation_batch,
):
    model = TinyPolicy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    registry.run_step(
        "behavior_cloning",
        model,
        imitation_batch,
        optimizer,
    )

    assert any(
        not torch.equal(before[name], parameter.detach())
        for name, parameter in model.named_parameters()
    )


class TinyContrastiveModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(2, 4)

    def contrastive_loss(self, first_view, second_view):
        first = torch.nn.functional.normalize(
            self.encoder(first_view), dim=-1
        )
        second = torch.nn.functional.normalize(
            self.encoder(second_view), dim=-1
        )
        representations = torch.cat((first, second), dim=0)
        logits = representations @ representations.T / 0.2

        batch_size = first_view.size(0)
        mask = torch.eye(
            2 * batch_size,
            dtype=torch.bool,
            device=logits.device,
        )
        logits = logits.masked_fill(mask, float("-inf"))

        targets = (
            torch.arange(2 * batch_size, device=logits.device)
            + batch_size
        ) % (2 * batch_size)

        return torch.nn.functional.cross_entropy(logits, targets)


@pytest.fixture
def contrastive_batch():
    return {
        "first_view": torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            dtype=torch.float32,
        ),
        "second_view": torch.tensor(
            [[0.9, 0.1], [0.1, 0.9], [0.8, 1.0]],
            dtype=torch.float32,
        ),
    }


def test_contrastive_learning_is_registered(registry):
    assert registry.is_registered("contrastive_learning")


def test_registry_builds_contrastive_learning(registry):
    algorithm = registry.build_algorithm("contrastive_learning")

    assert algorithm.learning_algorithm_name == "contrastive_learning"


def test_registry_executes_contrastive_learning_step(
    registry,
    contrastive_batch,
):
    model = TinyContrastiveModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    result = registry.run_step(
        "contrastive_learning",
        model,
        contrastive_batch,
        optimizer,
    )

    assert result["loss"] >= 0.0
    assert result["samples"] == 3.0


def test_registry_contrastive_step_updates_parameters(
    registry,
    contrastive_batch,
):
    model = TinyContrastiveModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    registry.run_step(
        "contrastive_learning",
        model,
        contrastive_batch,
        optimizer,
    )

    assert any(
        not torch.equal(before[name], parameter.detach())
        for name, parameter in model.named_parameters()
    )
