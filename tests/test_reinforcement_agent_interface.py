"""Tests for the reinforcement-learning agent interface."""

import inspect

import pytest

from core.learning.reinforcement.agents.base import (
    ReinforcementAgentInterface,
)
from core.learning.reinforcement.transitions import Transition


class DummyAgent(ReinforcementAgentInterface):
    """Minimal concrete implementation for interface tests."""

    def __init__(self, configured: bool = True):
        self._configured = configured
        self.last_transition = None
        self.last_context = None
        self.reset_called = False

    @property
    def is_configured(self):
        return self._configured

    def select_action(self, observation, deterministic=False):
        return 0

    def observe(self, transition, **context):
        self.last_transition = transition
        self.last_context = context

    def learn(self):
        return None

    def reset(self):
        self.reset_called = True


def make_transition():
    return Transition(
        state=[1.0, 2.0],
        action=0,
        reward=1.0,
        next_state=[2.0, 3.0],
        terminated=False,
        truncated=False,
    )


def test_interface_is_abstract():
    assert inspect.isabstract(ReinforcementAgentInterface)

    with pytest.raises(TypeError):
        ReinforcementAgentInterface()


def test_concrete_agent_can_be_instantiated():
    agent = DummyAgent()

    assert isinstance(agent, ReinforcementAgentInterface)
    assert agent.is_configured is True


def test_configuration_property_is_read_only():
    agent = DummyAgent()

    with pytest.raises(AttributeError):
        agent.is_configured = False


def test_unconfigured_agent_reports_false():
    agent = DummyAgent(configured=False)

    assert agent.is_configured is False


def test_select_action_returns_agent_action():
    agent = DummyAgent()

    assert agent.select_action([1.0, 2.0]) == 0
    assert agent.select_action([1.0, 2.0], deterministic=True) == 0


def test_observe_accepts_transition_and_context():
    agent = DummyAgent()
    transition = make_transition()

    agent.observe(transition, next_action=1)

    assert agent.last_transition is transition
    assert agent.last_context == {"next_action": 1}


def test_learn_can_return_none():
    agent = DummyAgent()

    assert agent.learn() is None


def test_reset_is_available():
    agent = DummyAgent()

    agent.reset()

    assert agent.reset_called is True


def test_transition_type_is_documented_in_observe_signature():
    annotation = inspect.signature(
        ReinforcementAgentInterface.observe
    ).parameters["transition"].annotation

    assert annotation is Transition
