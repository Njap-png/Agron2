import pytest
import torch
from torch import nn

from core.learning.imitation.behavior_cloning import BehaviorCloning


@pytest.fixture
def setup_cloning():
    torch.manual_seed(42)

    model = nn.Sequential(
        nn.Linear(3, 16),
        nn.ReLU(),
        nn.Linear(16, 2),
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    batch = {
        "observations": torch.randn(8, 3),
        "actions": torch.randint(0, 2, (8,)),
    }

    return BehaviorCloning(), model, optimizer, batch


def test_behavior_cloning_performs_training_step(setup_cloning):
    algorithm, model, optimizer, batch = setup_cloning

    metrics = algorithm.train_step(model, batch, optimizer)

    assert set(metrics) == {"loss", "accuracy", "samples"}
    assert metrics["loss"] >= 0
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["samples"] == 8.0


def test_behavior_cloning_updates_model_parameters(setup_cloning):
    algorithm, model, optimizer, batch = setup_cloning

    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    algorithm.train_step(model, batch, optimizer)

    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, model.parameters())
    )


def test_behavior_cloning_produces_gradients(setup_cloning):
    algorithm, model, optimizer, batch = setup_cloning

    algorithm.train_step(model, batch, optimizer)

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]

    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_behavior_cloning_restores_evaluation_mode(setup_cloning):
    algorithm, model, optimizer, batch = setup_cloning
    model.eval()

    algorithm.train_step(model, batch, optimizer)

    assert model.training is False


def test_behavior_cloning_preserves_training_mode(setup_cloning):
    algorithm, model, optimizer, batch = setup_cloning
    model.train()

    algorithm.train_step(model, batch, optimizer)

    assert model.training is True


def test_behavior_cloning_rejects_invalid_model(setup_cloning):
    algorithm, _, optimizer, batch = setup_cloning

    with pytest.raises(TypeError):
        algorithm.train_step("invalid", batch, optimizer)


def test_behavior_cloning_rejects_invalid_optimizer(setup_cloning):
    algorithm, model, _, batch = setup_cloning

    with pytest.raises(TypeError):
        algorithm.train_step(model, batch, "invalid")


def test_behavior_cloning_rejects_non_dictionary_batch(setup_cloning):
    algorithm, model, optimizer, _ = setup_cloning

    with pytest.raises(TypeError):
        algorithm.train_step(model, [], optimizer)


@pytest.mark.parametrize(
    "batch",
    [
        {},
        {"observations": torch.randn(2, 3)},
        {"actions": torch.tensor([0, 1])},
    ],
)
def test_behavior_cloning_rejects_missing_batch_fields(
    setup_cloning, batch
):
    algorithm, model, optimizer, _ = setup_cloning

    with pytest.raises(ValueError):
        algorithm.train_step(model, batch, optimizer)


def test_behavior_cloning_rejects_non_tensor_observations(setup_cloning):
    algorithm, model, optimizer, batch = setup_cloning
    batch["observations"] = [[1.0, 2.0, 3.0]]

    with pytest.raises(TypeError):
        algorithm.train_step(model, batch, optimizer)


def test_behavior_cloning_rejects_integer_observations(setup_cloning):
    algorithm, model, optimizer, batch = setup_cloning
    batch["observations"] = torch.ones(8, 3, dtype=torch.long)

    with pytest.raises(TypeError):
        algorithm.train_step(model, batch, optimizer)


def test_behavior_cloning_rejects_wrong_observation_dimensions(setup_cloning):
    algorithm, model, optimizer, batch = setup_cloning
    batch["observations"] = torch.randn(8, 3, 1)

    with pytest.raises(ValueError):
        algorithm.train_step(model, batch, optimizer)


def test_behavior_cloning_rejects_empty_observations(setup_cloning):
    algorithm, model, optimizer, batch = setup_cloning
    batch["observations"] = torch.empty(0, 3)
    batch["actions"] = torch.empty(0, dtype=torch.long)

    with pytest.raises(ValueError):
        algorithm.train_step(model, batch, optimizer)


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_behavior_cloning_rejects_non_finite_observations(
    setup_cloning, invalid_value
):
    algorithm, model, optimizer, batch = setup_cloning
    batch["observations"][0, 0] = invalid_value

    with pytest.raises(ValueError):
        algorithm.train_step(model, batch, optimizer)


def test_behavior_cloning_rejects_non_tensor_actions(setup_cloning):
    algorithm, model, optimizer, batch = setup_cloning
    batch["actions"] = [0] * 8

    with pytest.raises(TypeError):
        algorithm.train_step(model, batch, optimizer)


def test_behavior_cloning_rejects_floating_point_actions(setup_cloning):
    algorithm, model, optimizer, batch = setup_cloning
    batch["actions"] = torch.zeros(8, dtype=torch.float32)

    with pytest.raises(TypeError):
        algorithm.train_step(model, batch, optimizer)


def test_behavior_cloning_rejects_boolean_actions(setup_cloning):
    algorithm, model, optimizer, batch = setup_cloning
    batch["actions"] = torch.zeros(8, dtype=torch.bool)

    with pytest.raises(TypeError):
        algorithm.train_step(model, batch, optimizer)


def test_behavior_cloning_rejects_wrong_action_dimensions(setup_cloning):
    algorithm, model, optimizer, batch = setup_cloning
    batch["actions"] = torch.zeros(8, 1, dtype=torch.long)

    with pytest.raises(ValueError):
        algorithm.train_step(model, batch, optimizer)


def test_behavior_cloning_rejects_mismatched_batch_sizes(setup_cloning):
    algorithm, model, optimizer, batch = setup_cloning
    batch["actions"] = torch.zeros(7, dtype=torch.long)

    with pytest.raises(ValueError):
        algorithm.train_step(model, batch, optimizer)


def test_behavior_cloning_rejects_negative_actions(setup_cloning):
    algorithm, model, optimizer, batch = setup_cloning
    batch["actions"][0] = -1

    with pytest.raises(ValueError):
        algorithm.train_step(model, batch, optimizer)


def test_behavior_cloning_rejects_out_of_range_actions(setup_cloning):
    algorithm, model, optimizer, batch = setup_cloning
    batch["actions"][0] = 2

    with pytest.raises(ValueError):
        algorithm.train_step(model, batch, optimizer)


class InvalidOutputModel(nn.Module):
    def __init__(self, output):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.output = output

    def forward(self, observations):
        if callable(self.output):
            return self.output(observations)
        return self.output


@pytest.mark.parametrize(
    "output,exception",
    [
        ({"logits": torch.randn(2, 2)}, TypeError),
        (torch.randn(2, 2, 2), ValueError),
        (torch.randn(1, 2), ValueError),
        (torch.empty(2, 0), ValueError),
        (torch.ones(2, 2, dtype=torch.long), TypeError),
        (torch.tensor([[float("nan"), 0.0], [0.0, 1.0]]), ValueError),
    ],
)
def test_behavior_cloning_rejects_invalid_policy_outputs(
    output, exception
):
    algorithm = BehaviorCloning()
    model = InvalidOutputModel(output)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    batch = {
        "observations": torch.randn(2, 3),
        "actions": torch.tensor([0, 1]),
    }

    with pytest.raises(exception):
        algorithm.train_step(model, batch, optimizer)


def test_behavior_cloning_restores_mode_after_model_error():
    algorithm = BehaviorCloning()

    class FailingModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def forward(self, observations):
            raise RuntimeError("Expected test failure.")

    model = FailingModel()
    model.eval()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    batch = {
        "observations": torch.randn(2, 3),
        "actions": torch.tensor([0, 1]),
    }

    with pytest.raises(RuntimeError, match="Expected test failure"):
        algorithm.train_step(model, batch, optimizer)

    assert model.training is False


def test_behavior_cloning_rejects_optimizer_without_model_parameters(
    setup_cloning,
):
    algorithm, model, _, batch = setup_cloning
    unrelated_parameter = nn.Parameter(torch.ones(1))
    optimizer = torch.optim.SGD([unrelated_parameter], lr=0.01)

    with pytest.raises(ValueError, match="optimizer"):
        algorithm.train_step(model, batch, optimizer)


def test_behavior_cloning_rejects_model_without_parameters():
    algorithm = BehaviorCloning()
    model = nn.Identity()
    optimizer = torch.optim.SGD([nn.Parameter(torch.ones(1))], lr=0.01)

    batch = {
        "observations": torch.randn(2, 3),
        "actions": torch.tensor([0, 1]),
    }

    with pytest.raises(ValueError, match="parameters"):
        algorithm.train_step(model, batch, optimizer)