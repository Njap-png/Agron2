"""Tests for tabular reinforcement-learning agents."""

import pytest

from core.learning.reinforcement.agents.base import (
    ReinforcementAgentInterface,
)
from core.learning.reinforcement.agents.tabular import TabularAgent
from core.learning.reinforcement.q_learning import QLearning
from core.learning.reinforcement.sarsa import SARSA
from core.learning.reinforcement.transitions import Transition


ACTIONS = ("left", "right")


def make_transition(
    action="left",
    reward=5.0,
    terminated=False,
    truncated=False,
):
    return Transition(
        state="A",
        action=action,
        reward=reward,
        next_state="B",
        terminated=terminated,
        truncated=truncated,
    )


@pytest.mark.parametrize("algorithm_type", [QLearning, SARSA])
def test_tabular_agent_accepts_supported_algorithms(algorithm_type):
    agent = TabularAgent(algorithm_type(), ACTIONS)

    assert isinstance(agent, ReinforcementAgentInterface)
    assert agent.is_configured is True


@pytest.mark.parametrize("algorithm_type", [QLearning, SARSA])
def test_select_action_returns_available_action(algorithm_type):
    agent = TabularAgent(algorithm_type(seed=42), ACTIONS)

    assert agent.select_action("A") in ACTIONS


@pytest.mark.parametrize("algorithm_type", [QLearning, SARSA])
def test_deterministic_action_selection(algorithm_type):
    agent = TabularAgent(algorithm_type(epsilon=1.0), ACTIONS)

    assert agent.select_action("A", deterministic=True) == "left"


def test_q_learning_observe_and_learn():
    algorithm = QLearning(learning_rate=1.0, discount_factor=0.0)
    agent = TabularAgent(algorithm, ACTIONS)

    agent.observe(make_transition(), next_actions=["left", "right"])
    metrics = agent.learn()

    assert metrics == {"q_value": 5.0}
    assert algorithm.get_q_value("A", "left") == 5.0
    assert agent.learn() is None


def test_sarsa_observe_and_learn():
    algorithm = SARSA(learning_rate=1.0, discount_factor=0.0)
    agent = TabularAgent(algorithm, ACTIONS)

    agent.observe(make_transition(), next_action="right")
    metrics = agent.learn()

    assert metrics == {"q_value": 5.0}
    assert algorithm.get_q_value("A", "left") == 5.0


def test_q_learning_requires_next_actions():
    agent = TabularAgent(QLearning(), ACTIONS)

    with pytest.raises(ValueError, match="next_actions"):
        agent.observe(make_transition())


def test_sarsa_requires_next_action():
    agent = TabularAgent(SARSA(), ACTIONS)

    with pytest.raises(ValueError, match="next_action"):
        agent.observe(make_transition())


def test_q_learning_rejects_sarsa_context():
    agent = TabularAgent(QLearning(), ACTIONS)

    with pytest.raises(TypeError, match="next_actions"):
        agent.observe(make_transition(), next_action="right")


def test_sarsa_rejects_q_learning_context():
    agent = TabularAgent(SARSA(), ACTIONS)

    with pytest.raises(TypeError, match="next_action"):
        agent.observe(make_transition(), next_actions=["right"])


def test_q_learning_terminal_transition_needs_no_next_actions():
    algorithm = QLearning(learning_rate=1.0, discount_factor=0.9)
    agent = TabularAgent(algorithm, ACTIONS)

    agent.observe(make_transition(terminated=True))
    metrics = agent.learn()

    assert metrics == {"q_value": 5.0}


def test_sarsa_terminal_transition_needs_no_next_action():
    algorithm = SARSA(learning_rate=1.0, discount_factor=0.9)
    agent = TabularAgent(algorithm, ACTIONS)

    agent.observe(make_transition(terminated=True))
    metrics = agent.learn()

    assert metrics == {"q_value": 5.0}


def test_q_learning_truncated_transition_still_bootstraps():
    algorithm = QLearning(learning_rate=1.0, discount_factor=0.5)
    algorithm.update("B", "right", 10.0, "C", ["left"], terminated=True)
    agent = TabularAgent(algorithm, ACTIONS)

    transition = make_transition(truncated=True)
    agent.observe(transition, next_actions=["right"])

    assert agent.learn()["q_value"] == pytest.approx(10.0)


def test_sarsa_truncated_transition_still_bootstraps():
    algorithm = SARSA(learning_rate=1.0, discount_factor=0.5)
    algorithm.update("B", "right", 10.0, "C", "left", terminated=True)
    agent = TabularAgent(algorithm, ACTIONS)

    transition = make_transition(truncated=True)
    agent.observe(transition, next_action="right")

    assert agent.learn()["q_value"] == pytest.approx(10.0)


@pytest.mark.parametrize("algorithm_type", [QLearning, SARSA])
def test_observe_rejects_unavailable_transition_action(algorithm_type):
    agent = TabularAgent(algorithm_type(), ACTIONS)

    with pytest.raises(ValueError, match="Transition action"):
        agent.observe(make_transition(action="up"), next_actions=["left"])


def test_q_learning_rejects_duplicate_next_actions():
    agent = TabularAgent(QLearning(), ACTIONS)

    with pytest.raises(ValueError, match="unique"):
        agent.observe(
            make_transition(),
            next_actions=["left", "left"],
        )


def test_q_learning_rejects_unavailable_next_actions():
    agent = TabularAgent(QLearning(), ACTIONS)

    with pytest.raises(ValueError, match="available actions"):
        agent.observe(make_transition(), next_actions=["up"])


def test_sarsa_rejects_unavailable_next_action():
    agent = TabularAgent(SARSA(), ACTIONS)

    with pytest.raises(ValueError, match="available actions"):
        agent.observe(make_transition(), next_action="up")


def test_observe_rejects_non_transition():
    agent = TabularAgent(QLearning(), ACTIONS)

    with pytest.raises(TypeError, match="Transition"):
        agent.observe({"state": "A"})


def test_observe_does_not_replace_pending_transition():
    agent = TabularAgent(QLearning(learning_rate=1.0), ACTIONS)
    first = make_transition(reward=5.0)
    second = make_transition(reward=10.0)

    agent.observe(first, next_actions=["left"])

    with pytest.raises(RuntimeError, match="already pending"):
        agent.observe(second, next_actions=["right"])

    assert agent.learn()["q_value"] == 5.0


def test_failed_update_preserves_pending_transition(monkeypatch):
    algorithm = QLearning(learning_rate=1.0, discount_factor=0.0)
    agent = TabularAgent(algorithm, ACTIONS)
    agent.observe(make_transition(), next_actions=["left"])

    original_update = algorithm.update

    def failing_update(*args, **kwargs):
        raise RuntimeError("simulated update failure")

    monkeypatch.setattr(algorithm, "update", failing_update)

    with pytest.raises(RuntimeError, match="simulated"):
        agent.learn()

    monkeypatch.setattr(algorithm, "update", original_update)

    assert agent.learn()["q_value"] == 5.0


def test_reset_discards_pending_transition_without_changing_q_values():
    algorithm = QLearning()
    agent = TabularAgent(algorithm, ACTIONS)

    agent.observe(make_transition(), next_actions=["left"])
    agent.reset()

    assert agent.learn() is None
    assert algorithm.get_q_value("A", "left") == 0.0


def test_end_episode_decays_epsilon():
    algorithm = QLearning(epsilon=1.0, epsilon_decay=0.5)
    agent = TabularAgent(algorithm, ACTIONS)

    assert agent.end_episode() == pytest.approx(0.5)
    assert algorithm.epsilon == pytest.approx(0.5)


def test_end_episode_rejects_pending_transition():
    agent = TabularAgent(QLearning(), ACTIONS)
    agent.observe(make_transition(), next_actions=["left"])

    with pytest.raises(RuntimeError, match="pending"):
        agent.end_episode()


def test_constructor_rejects_unsupported_algorithm():
    with pytest.raises(TypeError, match="QLearning or SARSA"):
        TabularAgent(object(), ACTIONS)


@pytest.mark.parametrize(
    "actions, error",
    [
        ([], ValueError),
        ("left", TypeError),
        (["left", "left"], ValueError),
        (["left", []], TypeError),
    ],
)
def test_constructor_validates_actions(actions, error):
    with pytest.raises(error):
        TabularAgent(QLearning(), actions)


def test_q_learning_rejects_unhashable_next_actions():
    agent = TabularAgent(QLearning(), ACTIONS)

    with pytest.raises(TypeError, match="hashable"):
        agent.observe(
            make_transition(),
            next_actions=["left", []],
        )
