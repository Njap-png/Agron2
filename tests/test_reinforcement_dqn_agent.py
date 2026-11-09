"""Tests for the DQN reinforcement-learning agent adapter."""

import pytest
import torch

from core.learning.reinforcement.agents.base import (
    ReinforcementAgentInterface,
)
from core.learning.reinforcement.agents.dqn import DQNAgent
from core.learning.reinforcement.dqn import DQN
from core.learning.reinforcement.transitions import Transition


ACTIONS = ("left", "right")


def make_dqn(**kwargs):
    defaults = {
        "observation_dim": 4,
        "action_dim": 2,
        "seed": 42,
    }
    defaults.update(kwargs)
    return DQN(**defaults)


def make_transition(
    action="left",
    reward=1.0,
    terminated=False,
    truncated=False,
):
    return Transition(
        state=[0.0, 0.0, 0.0, 0.0],
        action=action,
        reward=reward,
        next_state=[1.0, 1.0, 1.0, 1.0],
        terminated=terminated,
        truncated=truncated,
    )


def test_dqn_agent_implements_reinforcement_interface():
    agent = DQNAgent(make_dqn(), ACTIONS)

    assert isinstance(agent, ReinforcementAgentInterface)
    assert agent.agent_name == "dqn"
    assert agent.is_configured is True


def test_dqn_agent_accepts_unconfigured_algorithm():
    agent = DQNAgent(DQN(), ACTIONS)

    assert agent.is_configured is False


def test_constructor_rejects_non_dqn_algorithm():
    with pytest.raises(TypeError, match="DQN"):
        DQNAgent(object(), ACTIONS)


@pytest.mark.parametrize("actions", [(), [], None, "left"])
def test_constructor_rejects_invalid_actions_collection(actions):
    with pytest.raises((TypeError, ValueError)):
        DQNAgent(DQN(), actions)


def test_constructor_rejects_unhashable_actions():
    with pytest.raises(TypeError, match="hashable"):
        DQNAgent(DQN(), ["left", []])


def test_constructor_rejects_duplicate_actions():
    with pytest.raises(ValueError, match="unique"):
        DQNAgent(DQN(), ["left", "left"])


def test_constructor_rejects_action_dimension_mismatch():
    with pytest.raises(ValueError, match="action dimension"):
        DQNAgent(make_dqn(action_dim=3), ACTIONS)


def test_configure_builds_dqn_using_action_count():
    algorithm = DQN(seed=42)
    agent = DQNAgent(algorithm, ACTIONS)

    agent.configure(observation_dim=4)

    assert agent.is_configured is True
    assert algorithm.observation_dim == 4
    assert algorithm.action_dim == 2


@pytest.mark.parametrize("value", [True, False, 4.0, "4", None])
def test_configure_rejects_non_integer_observation_dimension(value):
    agent = DQNAgent(DQN(), ACTIONS)

    with pytest.raises(TypeError, match="observation_dim"):
        agent.configure(value)


@pytest.mark.parametrize("value", [0, -1])
def test_configure_rejects_non_positive_observation_dimension(value):
    agent = DQNAgent(DQN(), ACTIONS)

    with pytest.raises(ValueError, match="positive"):
        agent.configure(value)


def test_configure_rejects_already_configured_dqn():
    agent = DQNAgent(make_dqn(), ACTIONS)

    with pytest.raises(RuntimeError, match="already configured"):
        agent.configure(4)


def test_select_action_maps_integer_to_environment_action(monkeypatch):
    agent = DQNAgent(make_dqn(), ACTIONS)

    monkeypatch.setattr(
        agent.algorithm,
        "choose_action",
        lambda observation, deterministic=False: 1,
    )

    assert agent.select_action([0.0] * 4) == "right"


def test_select_action_forwards_deterministic_flag(monkeypatch):
    agent = DQNAgent(make_dqn(), ACTIONS)
    captured = {}

    def choose_action(observation, deterministic=False):
        captured["deterministic"] = deterministic
        return 0

    monkeypatch.setattr(agent.algorithm, "choose_action", choose_action)

    assert agent.select_action([0.0] * 4, deterministic=True) == "left"
    assert captured["deterministic"] is True


@pytest.mark.parametrize("index", [True, -1, 2, 1.5, "1", None])
def test_select_action_rejects_invalid_algorithm_action_index(
    monkeypatch,
    index,
):
    agent = DQNAgent(make_dqn(), ACTIONS)

    monkeypatch.setattr(
        agent.algorithm,
        "choose_action",
        lambda observation, deterministic=False: index,
    )

    with pytest.raises(RuntimeError, match="action index"):
        agent.select_action([0.0] * 4)


def test_select_action_requires_configured_algorithm():
    agent = DQNAgent(DQN(), ACTIONS)

    with pytest.raises(RuntimeError, match="configured"):
        agent.select_action([0.0] * 4)


def test_observe_maps_environment_action_to_integer():
    algorithm = make_dqn()
    agent = DQNAgent(algorithm, ACTIONS)

    agent.observe(make_transition(action="right"))

    assert len(algorithm.replay_buffer) == 1

    stored = algorithm.replay_buffer.sample(1)[0]

    assert stored.action == 1
    assert stored.reward == 1.0


def test_observe_preserves_transition_flags():
    algorithm = make_dqn()
    agent = DQNAgent(algorithm, ACTIONS)

    agent.observe(
        make_transition(
            terminated=True,
            truncated=True,
        )
    )

    stored = algorithm.replay_buffer.sample(1)[0]

    assert stored.terminated is True
    assert stored.truncated is True


def test_observe_preserves_truncation_without_termination():
    algorithm = make_dqn()
    agent = DQNAgent(algorithm, ACTIONS)

    agent.observe(make_transition(truncated=True))

    stored = algorithm.replay_buffer.sample(1)[0]

    assert stored.terminated is False
    assert stored.truncated is True


def test_observe_rejects_non_transition():
    agent = DQNAgent(make_dqn(), ACTIONS)

    with pytest.raises(TypeError, match="Transition"):
        agent.observe(object())


def test_observe_rejects_unknown_context():
    agent = DQNAgent(make_dqn(), ACTIONS)

    with pytest.raises(TypeError, match="context"):
        agent.observe(make_transition(), next_action="right")


def test_observe_rejects_unknown_environment_action():
    agent = DQNAgent(make_dqn(), ACTIONS)

    with pytest.raises(ValueError, match="not available"):
        agent.observe(make_transition(action="jump"))


def test_observe_requires_configured_algorithm():
    agent = DQNAgent(DQN(), ACTIONS)

    with pytest.raises(RuntimeError, match="configured"):
        agent.observe(make_transition())


def test_learn_returns_none_when_replay_is_insufficient():
    algorithm = make_dqn(batch_size=2)
    agent = DQNAgent(algorithm, ACTIONS)

    agent.observe(make_transition())

    assert agent.learn() is None
    assert len(algorithm.replay_buffer) == 1


def test_learn_delegates_to_dqn_training():
    algorithm = make_dqn(batch_size=2)
    agent = DQNAgent(algorithm, ACTIONS)

    agent.observe(make_transition(action="left", reward=1.0))
    agent.observe(make_transition(action="right", reward=2.0))

    metrics = agent.learn()

    assert metrics is not None
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert metrics["updates"] == 1.0
    assert len(algorithm.replay_buffer) == 2


def test_reset_preserves_replay_memory_and_epsilon():
    algorithm = make_dqn(epsilon=0.8)
    agent = DQNAgent(algorithm, ACTIONS)

    agent.observe(make_transition())
    original_epsilon = algorithm.epsilon

    agent.reset()

    assert len(algorithm.replay_buffer) == 1
    assert algorithm.epsilon == original_epsilon


def test_end_episode_decays_epsilon():
    algorithm = make_dqn(epsilon=1.0, epsilon_decay=0.5)
    agent = DQNAgent(algorithm, ACTIONS)

    result = agent.end_episode()

    assert result == pytest.approx(0.5)
    assert algorithm.epsilon == pytest.approx(0.5)


def test_end_episode_respects_minimum_epsilon():
    algorithm = make_dqn(
        epsilon=0.2,
        epsilon_decay=0.5,
        min_epsilon=0.1,
    )
    agent = DQNAgent(algorithm, ACTIONS)

    assert agent.end_episode() == pytest.approx(0.1)
    assert agent.end_episode() == pytest.approx(0.1)
