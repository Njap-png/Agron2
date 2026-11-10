import pytest
import torch
from torch import nn

from core.learning.imitation.evaluation import ImitationEvaluator


class SimplePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)

    def forward(self, observations):
        return self.linear(observations)


class InvalidOutputPolicy(nn.Module):
    def __init__(self, output):
        super().__init__()
        self.parameter = nn.Parameter(torch.zeros(1))
        self.output = output

    def forward(self, observations):
        if self.output == "not_tensor":
            return "invalid"
        if self.output == "wrong_dimensions":
            return torch.zeros(observations.shape[0])
        if self.output == "wrong_batch":
            return torch.zeros(observations.shape[0] + 1, 2)
        if self.output == "empty_actions":
            return torch.empty(observations.shape[0], 0)
        if self.output == "integer":
            return torch.zeros(observations.shape[0], 2, dtype=torch.long)
        if self.output == "non_finite":
            return torch.full((observations.shape[0], 2), float("nan"))
        return self.parameter.expand(observations.shape[0], 2)


def make_batch(observations=None, actions=None):
    if observations is None:
        observations = [[1.0, 0.0], [0.0, 1.0]]
    if actions is None:
        actions = [0, 1]

    return {
        "observations": torch.tensor(observations, dtype=torch.float32),
        "actions": torch.tensor(actions, dtype=torch.long),
    }


def make_perfect_policy():
    model = SimplePolicy()

    with torch.no_grad():
        model.linear.weight.copy_(
            torch.tensor([[5.0, -5.0], [-5.0, 5.0]])
        )
        model.linear.bias.zero_()

    return model


def test_evaluator_returns_expected_metrics():
    model = make_perfect_policy()
    batch = make_batch()

    result = ImitationEvaluator.evaluate(model, [batch])

    assert set(result) == {"loss", "accuracy", "samples"}
    assert result["loss"] >= 0.0
    assert result["accuracy"] == 1.0
    assert result["samples"] == 2.0


def test_evaluator_handles_multiple_batches():
    model = make_perfect_policy()

    batches = [
        make_batch(
            observations=[[1.0, 0.0], [0.0, 1.0]],
            actions=[0, 1],
        ),
        make_batch(
            observations=[[1.0, 0.0]],
            actions=[0],
        ),
    ]

    result = ImitationEvaluator.evaluate(model, batches)

    assert result["accuracy"] == 1.0
    assert result["samples"] == 3.0


def test_evaluator_handles_uneven_batch_sizes():
    model = make_perfect_policy()

    batches = [
        make_batch(
            observations=[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]],
            actions=[0, 1, 0],
        ),
        make_batch(
            observations=[[0.0, 1.0]],
            actions=[0],
        ),
    ]

    result = ImitationEvaluator.evaluate(model, batches)

    assert result["samples"] == 4.0
    assert result["accuracy"] == 0.75


def test_evaluation_does_not_modify_model_parameters():
    model = make_perfect_policy()
    before = [parameter.detach().clone() for parameter in model.parameters()]

    ImitationEvaluator.evaluate(model, [make_batch()])

    for original, current in zip(before, model.parameters()):
        assert torch.equal(original, current)


def test_evaluation_does_not_create_gradients():
    model = make_perfect_policy()

    ImitationEvaluator.evaluate(model, [make_batch()])

    assert all(parameter.grad is None for parameter in model.parameters())


def test_evaluator_restores_training_mode():
    model = make_perfect_policy()
    model.train()

    ImitationEvaluator.evaluate(model, [make_batch()])

    assert model.training is True


def test_evaluator_restores_evaluation_mode():
    model = make_perfect_policy()
    model.eval()

    ImitationEvaluator.evaluate(model, [make_batch()])

    assert model.training is False


def test_evaluator_restores_mode_after_error():
    model = make_perfect_policy()
    model.train()

    with pytest.raises(ValueError, match="finite"):
        ImitationEvaluator.evaluate(
            model,
            [make_batch(observations=[[float("nan"), 0.0]])],
        )

    assert model.training is True


def test_evaluator_rejects_non_module_model():
    with pytest.raises(TypeError, match="torch.nn.Module"):
        ImitationEvaluator.evaluate(object(), [make_batch()])


@pytest.mark.parametrize("batches", ["invalid", b"invalid", make_batch()])
def test_evaluator_rejects_invalid_batch_collection(batches):
    model = make_perfect_policy()

    with pytest.raises(TypeError, match="iterable"):
        ImitationEvaluator.evaluate(model, batches)


def test_evaluator_rejects_empty_batches():
    model = make_perfect_policy()

    with pytest.raises(ValueError, match="empty collection"):
        ImitationEvaluator.evaluate(model, [])


def test_evaluator_rejects_non_mapping_batch():
    model = make_perfect_policy()

    with pytest.raises(TypeError, match="mapping"):
        ImitationEvaluator.evaluate(model, [torch.zeros(2, 2)])


def test_evaluator_rejects_missing_batch_fields():
    model = make_perfect_policy()

    with pytest.raises(ValueError, match="observations"):
        ImitationEvaluator.evaluate(model, [{"observations": torch.ones(2, 2)}])


def test_evaluator_rejects_non_tensor_observations():
    model = make_perfect_policy()
    batch = {"observations": [[1.0, 0.0]], "actions": torch.tensor([0])}

    with pytest.raises(TypeError, match="observations"):
        ImitationEvaluator.evaluate(model, [batch])


def test_evaluator_rejects_non_tensor_actions():
    model = make_perfect_policy()
    batch = {"observations": torch.ones(1, 2), "actions": [0]}

    with pytest.raises(TypeError, match="actions"):
        ImitationEvaluator.evaluate(model, [batch])


@pytest.mark.parametrize(
    "observations",
    [
        torch.ones(2, 2, dtype=torch.long),
        torch.ones(2, 2, dtype=torch.bool),
        torch.ones(2, 2, dtype=torch.complex64),
    ],
)
def test_evaluator_rejects_invalid_observation_dtype(observations):
    model = make_perfect_policy()
    batch = {"observations": observations, "actions": torch.tensor([0, 1])}

    with pytest.raises(TypeError, match="floating-point"):
        ImitationEvaluator.evaluate(model, [batch])


@pytest.mark.parametrize(
    "observations",
    [
        torch.ones(2),
        torch.ones(2, 2, 2),
        torch.empty(0, 2),
        torch.empty(2, 0),
    ],
)
def test_evaluator_rejects_invalid_observation_shape(observations):
    model = make_perfect_policy()
    batch = {"observations": observations, "actions": torch.zeros(
        observations.shape[0] if observations.ndim > 0 else 1,
        dtype=torch.long,
    )}

    with pytest.raises(ValueError):
        ImitationEvaluator.evaluate(model, [batch])


def test_evaluator_rejects_non_finite_observations():
    model = make_perfect_policy()

    with pytest.raises(ValueError, match="finite"):
        ImitationEvaluator.evaluate(
            model,
            [make_batch(observations=[[float("inf"), 0.0]], actions=[0])],
        )


@pytest.mark.parametrize(
    "actions",
    [
        torch.tensor([0.0, 1.0]),
        torch.tensor([True, False]),
        torch.tensor([0 + 0j, 1 + 0j]),
    ],
)
def test_evaluator_rejects_invalid_action_dtype(actions):
    model = make_perfect_policy()
    batch = {"observations": torch.ones(2, 2), "actions": actions}

    with pytest.raises(TypeError, match="integer"):
        ImitationEvaluator.evaluate(model, [batch])


@pytest.mark.parametrize(
    "actions",
    [
        torch.tensor([[0, 1]]),
        torch.tensor([0]),
    ],
)
def test_evaluator_rejects_invalid_action_shape_or_count(actions):
    model = make_perfect_policy()
    batch = {"observations": torch.ones(2, 2), "actions": actions}

    with pytest.raises(ValueError):
        ImitationEvaluator.evaluate(model, [batch])


@pytest.mark.parametrize(
    "output",
    [
        "not_tensor",
        "wrong_dimensions",
        "wrong_batch",
        "empty_actions",
        "integer",
        "non_finite",
    ],
)
def test_evaluator_rejects_invalid_policy_outputs(output):
    model = InvalidOutputPolicy(output)

    with pytest.raises((TypeError, ValueError)):
        ImitationEvaluator.evaluate(model, [make_batch()])


@pytest.mark.parametrize(
    "actions",
    [
        torch.tensor([-1, 0]),
        torch.tensor([0, 2]),
    ],
)
def test_evaluator_rejects_actions_outside_policy_range(actions):
    model = make_perfect_policy()
    batch = {"observations": torch.ones(2, 2), "actions": actions}

    with pytest.raises(ValueError, match="action index"):
        ImitationEvaluator.evaluate(model, [batch])


def test_evaluator_rejects_parameterless_model():
    model = nn.Identity()

    with pytest.raises(ValueError, match="parameters"):
        ImitationEvaluator.evaluate(model, [make_batch()])