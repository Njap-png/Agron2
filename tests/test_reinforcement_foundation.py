from dataclasses import FrozenInstanceError

import pytest

from core.learning.reinforcement.interfaces import EnvironmentInterface
from core.learning.reinforcement.transitions import Transition


class TinyEnvironment(EnvironmentInterface):
    def reset(self, seed=None):
        return 0, {}

    def step(self, action):
        return 1, 1.0, False, False, {}

    def close(self):
        pass


def test_environment_interface_can_be_implemented():
    environment = TinyEnvironment()
    observation, info = environment.reset(seed=42)

    assert observation == 0
    assert info == {}


def test_environment_interface_uses_five_value_step_result():
    environment = TinyEnvironment()
    result = environment.step(1)

    assert result == (1, 1.0, False, False, {})


def test_environment_interface_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        EnvironmentInterface()


def test_transition_stores_all_experience_fields():
    transition = Transition(0, 1, 2.5, 1, False, True)

    assert transition.state == 0
    assert transition.action == 1
    assert transition.reward == 2.5
    assert transition.next_state == 1
    assert transition.terminated is False
    assert transition.truncated is True


def test_transition_accepts_terminal_state():
    transition = Transition([1, 2], 0, 1, [3, 4], True, False)

    assert transition.terminated is True
    assert transition.truncated is False


def test_transition_is_immutable():
    transition = Transition(0, 1, 1.0, 1, False, False)

    with pytest.raises(FrozenInstanceError):
        transition.reward = 5.0


@pytest.mark.parametrize("reward", [float("nan"), float("inf"), float("-inf")])
def test_transition_rejects_non_finite_rewards(reward):
    with pytest.raises(ValueError):
        Transition(0, 1, reward, 1, False, False)


def test_transition_rejects_boolean_reward():
    with pytest.raises(TypeError):
        Transition(0, 1, True, 1, False, False)


@pytest.mark.parametrize("flag", [0, 1, None, "yes"])
def test_transition_rejects_non_boolean_episode_flags(flag):
    with pytest.raises(TypeError):
        Transition(0, 1, 1.0, 1, flag, False)
