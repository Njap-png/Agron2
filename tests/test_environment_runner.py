from collections.abc import Mapping

import pytest

from core.learning.reinforcement.environment_runner import (
    EnvironmentRunner,
    EpisodeResult,
)
from core.learning.reinforcement.interfaces import EnvironmentInterface


class ScriptedEnvironment(EnvironmentInterface):
    def __init__(self, steps):
        self.steps = list(steps)
        self.reset_seeds = []
        self.actions = []
        self.close_count = 0
        self.reset_count = 0

    def reset(self, seed=None):
        self.reset_seeds.append(seed)
        self.reset_count += 1
        return 0, {"reset": True}

    def step(self, action):
        self.actions.append(action)

        if not self.steps:
            raise RuntimeError("No scripted steps remain.")

        return self.steps.pop(0)

    def close(self):
        self.close_count += 1


def make_step(
    observation,
    reward=1.0,
    terminated=False,
    truncated=False,
    info=None,
):
    return (
        observation,
        reward,
        terminated,
        truncated,
        {} if info is None else info,
    )


def test_runner_executes_episode_and_accumulates_rewards():
    environment = ScriptedEnvironment([
        make_step(1, 1.5),
        make_step(2, 2.5),
        make_step(3, 3.0, terminated=True),
    ])
    runner = EnvironmentRunner(environment)

    result = runner.run_episode(lambda observation: observation + 1)

    assert isinstance(result, EpisodeResult)
    assert result.total_reward == 7.0
    assert result.total_steps == 3
    assert result.terminated is True
    assert result.truncated is False
    assert result.final_observation == 3
    assert environment.actions == [1, 2, 3]


def test_runner_preserves_environment_termination():
    environment = ScriptedEnvironment([
        make_step(1, terminated=True),
    ])

    result = EnvironmentRunner(environment).run_episode(lambda _: 0)

    assert result.terminated is True
    assert result.truncated is False
    assert result.total_steps == 1


def test_runner_preserves_environment_truncation():
    environment = ScriptedEnvironment([
        make_step(1, truncated=True),
    ])

    result = EnvironmentRunner(environment).run_episode(lambda _: 0)

    assert result.terminated is False
    assert result.truncated is True


def test_runner_imposes_maximum_step_truncation():
    environment = ScriptedEnvironment([
        make_step(1),
        make_step(2),
        make_step(3),
    ])

    result = EnvironmentRunner(environment).run_episode(
        lambda _: 0,
        max_steps=2,
    )

    assert result.total_steps == 2
    assert result.truncated is True
    assert result.terminated is False
    assert result.final_observation == 2


def test_environment_boundary_takes_precedence_at_step_limit():
    environment = ScriptedEnvironment([
        make_step(1, terminated=True),
    ])

    result = EnvironmentRunner(environment).run_episode(
        lambda _: 0,
        max_steps=1,
    )

    assert result.terminated is True
    assert result.truncated is False


def test_runner_forwards_reset_seed():
    environment = ScriptedEnvironment([
        make_step(1, terminated=True),
    ])

    EnvironmentRunner(environment).run_episode(
        lambda _: 0,
        seed=42,
    )

    assert environment.reset_seeds == [42]


def test_runner_can_execute_multiple_episodes():
    environment = ScriptedEnvironment([
        make_step(1, terminated=True),
        make_step(2, terminated=True),
    ])
    runner = EnvironmentRunner(environment)

    first = runner.run_episode(lambda _: 0, seed=10)
    second = runner.run_episode(lambda _: 0, seed=20)

    assert first.total_steps == 1
    assert second.total_steps == 1
    assert environment.reset_count == 2
    assert environment.reset_seeds == [10, 20]


def test_runner_returns_immutable_final_info():
    environment = ScriptedEnvironment([
        make_step(1, terminated=True, info={"score": 5}),
    ])

    result = EnvironmentRunner(environment).run_episode(lambda _: 0)

    assert result.final_info["score"] == 5
    assert isinstance(result.final_info, Mapping)

    with pytest.raises(TypeError):
        result.final_info["score"] = 10


def test_runner_rejects_non_environment():
    with pytest.raises(TypeError, match="EnvironmentInterface"):
        EnvironmentRunner(object())


@pytest.mark.parametrize("policy", [None, 42, "policy"])
def test_runner_rejects_non_callable_policy(policy):
    environment = ScriptedEnvironment([])

    with pytest.raises(TypeError, match="policy must be callable"):
        EnvironmentRunner(environment).run_episode(policy)


@pytest.mark.parametrize("seed", [True, 1.5, "42"])
def test_runner_rejects_invalid_seed(seed):
    environment = ScriptedEnvironment([])

    with pytest.raises(TypeError, match="seed"):
        EnvironmentRunner(environment).run_episode(lambda _: 0, seed=seed)


@pytest.mark.parametrize("max_steps", [0, -1])
def test_runner_rejects_non_positive_max_steps(max_steps):
    environment = ScriptedEnvironment([])

    with pytest.raises(ValueError, match="max_steps"):
        EnvironmentRunner(environment).run_episode(
            lambda _: 0,
            max_steps=max_steps,
        )


@pytest.mark.parametrize("max_steps", [True, 1.5, "3"])
def test_runner_rejects_non_integer_max_steps(max_steps):
    environment = ScriptedEnvironment([])

    with pytest.raises(TypeError, match="max_steps"):
        EnvironmentRunner(environment).run_episode(
            lambda _: 0,
            max_steps=max_steps,
        )


@pytest.mark.parametrize(
    "reset_result",
    [None, 0, (0,), (0, {}, "extra")],
)
def test_runner_rejects_malformed_reset_result(reset_result):
    class BadResetEnvironment(ScriptedEnvironment):
        def reset(self, seed=None):
            return reset_result

    runner = EnvironmentRunner(BadResetEnvironment([]))

    with pytest.raises(ValueError, match="reset"):
        runner.run_episode(lambda _: 0)


def test_runner_rejects_non_mapping_reset_info():
    class BadResetInfoEnvironment(ScriptedEnvironment):
        def reset(self, seed=None):
            return 0, []

    runner = EnvironmentRunner(BadResetInfoEnvironment([]))

    with pytest.raises(TypeError, match="reset info"):
        runner.run_episode(lambda _: 0)


@pytest.mark.parametrize(
    "step_result",
    [None, 0, (1,), (1, 1.0, False, False), (1, 1.0, False, False, {}, 6)],
)
def test_runner_rejects_malformed_step_result(step_result):
    class BadStepEnvironment(ScriptedEnvironment):
        def step(self, action):
            return step_result

    runner = EnvironmentRunner(BadStepEnvironment([]))

    with pytest.raises(ValueError, match="five values"):
        runner.run_episode(lambda _: 0)


@pytest.mark.parametrize("reward", [True, "1.0", None])
def test_runner_rejects_invalid_reward_type(reward):
    environment = ScriptedEnvironment([
        make_step(1, reward=reward, terminated=True),
    ])

    with pytest.raises(TypeError, match="reward"):
        EnvironmentRunner(environment).run_episode(lambda _: 0)


@pytest.mark.parametrize("reward", [float("nan"), float("inf"), float("-inf")])
def test_runner_rejects_non_finite_reward(reward):
    environment = ScriptedEnvironment([
        make_step(1, reward=reward, terminated=True),
    ])

    with pytest.raises(ValueError, match="finite"):
        EnvironmentRunner(environment).run_episode(lambda _: 0)


@pytest.mark.parametrize("flag", [0, 1, None, "yes"])
def test_runner_rejects_invalid_termination_flag(flag):
    environment = ScriptedEnvironment([
        make_step(1, terminated=flag),
    ])

    with pytest.raises(TypeError, match="terminated"):
        EnvironmentRunner(environment).run_episode(lambda _: 0)


@pytest.mark.parametrize("flag", [0, 1, None, "yes"])
def test_runner_rejects_invalid_truncation_flag(flag):
    environment = ScriptedEnvironment([
        make_step(1, truncated=flag),
    ])

    with pytest.raises(TypeError, match="truncated"):
        EnvironmentRunner(environment).run_episode(lambda _: 0)


def test_runner_rejects_non_mapping_step_info():
    environment = ScriptedEnvironment([
        (1, 1.0, True, False, []),
    ])

    with pytest.raises(TypeError, match="step info"):
        EnvironmentRunner(environment).run_episode(lambda _: 0)


def test_runner_close_is_idempotent():
    environment = ScriptedEnvironment([])
    runner = EnvironmentRunner(environment)

    runner.close()
    runner.close()

    assert runner.is_closed is True
    assert environment.close_count == 1


def test_runner_cannot_run_after_close():
    environment = ScriptedEnvironment([])
    runner = EnvironmentRunner(environment)
    runner.close()

    with pytest.raises(RuntimeError, match="closed"):
        runner.run_episode(lambda _: 0)


def test_runner_context_manager_closes_environment():
    environment = ScriptedEnvironment([])

    with EnvironmentRunner(environment) as runner:
        assert runner.is_closed is False

    assert runner.is_closed is True
    assert environment.close_count == 1


def test_runner_context_manager_closes_environment_after_exception():
    environment = ScriptedEnvironment([])

    with pytest.raises(RuntimeError, match="expected failure"):
        with EnvironmentRunner(environment):
            raise RuntimeError("expected failure")

    assert environment.close_count == 1


def test_runner_cannot_enter_context_after_close():
    runner = EnvironmentRunner(ScriptedEnvironment([]))
    runner.close()

    with pytest.raises(RuntimeError, match="closed"):
        with runner:
            pass


def test_runner_propagates_policy_exception():
    environment = ScriptedEnvironment([
        make_step(1),
    ])

    def failing_policy(_):
        raise RuntimeError("policy failure")

    with pytest.raises(RuntimeError, match="policy failure"):
        EnvironmentRunner(environment).run_episode(failing_policy)


def test_runner_propagates_environment_exception():
    class FailingEnvironment(ScriptedEnvironment):
        def step(self, action):
            raise RuntimeError("environment failure")

    with pytest.raises(RuntimeError, match="environment failure"):
        EnvironmentRunner(FailingEnvironment([])).run_episode(lambda _: 0)
