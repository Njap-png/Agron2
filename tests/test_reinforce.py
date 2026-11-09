import copy

import pytest
import torch

from core.learning.reinforcement.reinforce import REINFORCE


def test_zero_argument_construction_and_configuration():
    algorithm = REINFORCE()

    assert not algorithm.is_configured

    algorithm.configure(4, 2)

    assert algorithm.is_configured
    assert algorithm.observation_dim == 4
    assert algorithm.action_dim == 2


def test_configuration_only_allowed_once():
    algorithm = REINFORCE(4, 2)

    with pytest.raises(RuntimeError):
        algorithm.configure(4, 2)


@pytest.mark.parametrize(
    "observation_dim, action_dim",
    [(0, 2), (4, 0), (-1, 2), (4, -1), (True, 2), (4, 2.5)],
)
def test_invalid_dimensions(observation_dim, action_dim):
    with pytest.raises((TypeError, ValueError)):
        REINFORCE(observation_dim, action_dim)


def test_seeded_initialization_and_action_sampling_are_reproducible():
    first = REINFORCE(4, 3, seed=123)
    second = REINFORCE(4, 3, seed=123)

    observation = [0.1, 0.2, 0.3, 0.4]

    assert all(
        torch.equal(a, b)
        for a, b in zip(
            first.network.parameters(),
            second.network.parameters(),
        )
    )

    assert first.select_action(observation) == second.select_action(
        observation
    )


def test_deterministic_action_selection():
    algorithm = REINFORCE(4, 3, seed=42)

    observation = [0.1, 0.2, 0.3, 0.4]

    first = algorithm.select_action(observation, deterministic=True)
    second = algorithm.select_action(observation, deterministic=True)

    assert first == second
    assert 0 <= first[0] < 3
    assert torch.isfinite(torch.tensor(first[1]))


def test_invalid_observations_are_rejected():
    algorithm = REINFORCE(4, 2)

    with pytest.raises(ValueError):
        algorithm.select_action([1.0, 2.0])

    with pytest.raises(ValueError):
        algorithm.select_action([1.0, 2.0, 3.0, float("nan")])

    with pytest.raises(ValueError):
        algorithm.select_action([[1.0, 2.0, 3.0, 4.0]])


def test_invalid_actions_and_rewards_are_rejected():
    algorithm = REINFORCE(4, 2)

    observation = [0.1, 0.2, 0.3, 0.4]

    with pytest.raises(ValueError):
        algorithm.remember(observation, 2, 1.0)

    with pytest.raises(TypeError):
        algorithm.remember(observation, 0.5, 1.0)

    with pytest.raises(ValueError):
        algorithm.remember(observation, 0, float("nan"))

    assert len(algorithm.episode_rewards) == 0


def test_invalid_log_probability_is_rejected():
    algorithm = REINFORCE(4, 2)

    with pytest.raises(ValueError):
        algorithm.remember(
            [0.1, 0.2, 0.3, 0.4],
            0,
            1.0,
            float("inf"),
        )

    assert len(algorithm.episode_rewards) == 0


def test_discounted_returns():
    algorithm = REINFORCE(4, 2, gamma=0.9)

    algorithm.remember([0.1, 0.2, 0.3, 0.4], 0, 1.0)
    algorithm.remember([0.2, 0.3, 0.4, 0.5], 1, 2.0)

    returns = algorithm.compute_returns()

    assert torch.allclose(
        returns,
        torch.tensor([2.8, 2.0]),
        atol=1e-6,
    )


def test_empty_episode_cannot_compute_returns():
    algorithm = REINFORCE(4, 2)

    with pytest.raises(RuntimeError):
        algorithm.compute_returns()


def test_empty_episode_update_returns_none():
    algorithm = REINFORCE(4, 2)

    assert algorithm.update() is None
    assert algorithm.update_count == 0


def test_successful_update_changes_policy_and_clears_episode():
    algorithm = REINFORCE(4, 2, seed=42)

    before = [
        parameter.detach().clone()
        for parameter in algorithm.network.parameters()
    ]

    algorithm.remember([0.1, 0.2, 0.3, 0.4], 0, 1.0)
    algorithm.remember([0.2, 0.3, 0.4, 0.5], 1, -0.2)

    metrics = algorithm.update()

    assert metrics is not None
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert metrics["episode_length"] == 2.0
    assert metrics["updates"] == 1.0
    assert algorithm.update_count == 1
    assert len(algorithm.episode_rewards) == 0

    assert any(
        not torch.equal(old, new)
        for old, new in zip(
            before,
            algorithm.network.parameters(),
        )
    )


def test_normalized_returns_are_finite():
    algorithm = REINFORCE(
        4,
        2,
        normalize_returns=True,
    )

    algorithm.remember([0.1, 0.2, 0.3, 0.4], 0, 1.0)
    algorithm.remember([0.2, 0.3, 0.4, 0.5], 1, 2.0)

    returns = algorithm.compute_returns()

    assert torch.isfinite(returns).all()

    metrics = algorithm.update()

    assert metrics is not None
    assert torch.isfinite(torch.tensor(metrics["loss"]))


def test_failed_optimizer_update_rolls_back_model_and_preserves_episode(
    monkeypatch,
):
    algorithm = REINFORCE(4, 2, seed=42)

    algorithm.remember([0.1, 0.2, 0.3, 0.4], 0, 1.0)

    original_model = copy.deepcopy(algorithm.network.state_dict())
    original_optimizer = copy.deepcopy(algorithm.optimizer.state_dict())

    def failing_step(*args, **kwargs):
        with torch.no_grad():
            next(algorithm.network.parameters()).add_(1.0)

        raise RuntimeError("Simulated optimizer failure.")

    monkeypatch.setattr(algorithm.optimizer, "step", failing_step)

    with pytest.raises(RuntimeError, match="Simulated optimizer failure"):
        algorithm.update()

    for name, value in algorithm.network.state_dict().items():
        assert torch.equal(value, original_model[name])

    assert algorithm.optimizer.state_dict() == original_optimizer
    assert algorithm.update_count == 0
    assert len(algorithm.episode_rewards) == 1


def test_reset_episode_clears_all_episode_data():
    algorithm = REINFORCE(4, 2)

    algorithm.remember([0.1, 0.2, 0.3, 0.4], 0, 1.0)

    algorithm.reset_episode()

    assert algorithm.episode_observations == []
    assert algorithm.episode_actions == []
    assert algorithm.episode_rewards == []
    assert algorithm.episode_log_probabilities == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"learning_rate": 0},
        {"learning_rate": float("nan")},
        {"gamma": -0.1},
        {"gamma": 1.1},
        {"gradient_clip": 0},
    ],
)
def test_invalid_hyperparameters(kwargs):
    with pytest.raises((TypeError, ValueError)):
        REINFORCE(**kwargs)
