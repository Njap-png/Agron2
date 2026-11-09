"""Shared environment interaction and episode execution for reinforcement learning."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any

from core.learning.reinforcement.interfaces import EnvironmentInterface


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    """Immutable summary of one completed environment episode."""

    total_reward: float
    total_steps: int
    terminated: bool
    truncated: bool
    final_observation: Any
    final_info: Mapping[str, Any]


class EnvironmentRunner:
    """
    Execute policies in an environment and collect episode statistics.

    The runner does not train algorithms or store replay experiences.
    It can be reused across episodes until explicitly closed.
    """

    def __init__(self, environment: EnvironmentInterface):
        if not isinstance(environment, EnvironmentInterface):
            raise TypeError(
                "environment must implement EnvironmentInterface."
            )

        self.environment = environment
        self._closed = False

    @property
    def is_closed(self) -> bool:
        """Return whether the runner has been closed."""
        return self._closed

    def run_episode(
        self,
        policy: Callable[[Any], Any],
        seed: int | None = None,
        max_steps: int | None = None,
    ) -> EpisodeResult:
        """
        Run one episode using policy(observation) to select each action.

        A runner-imposed step limit is recorded as truncation, not
        environment termination.
        """

        if self._closed:
            raise RuntimeError("Cannot run an episode after the runner is closed.")

        if not callable(policy):
            raise TypeError("policy must be callable.")

        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, Integral)
        ):
            raise TypeError("seed must be an integer or None.")

        if max_steps is not None:
            if isinstance(max_steps, bool) or not isinstance(max_steps, Integral):
                raise TypeError("max_steps must be a positive integer or None.")
            if max_steps <= 0:
                raise ValueError("max_steps must be greater than zero.")

        reset_result = self.environment.reset(
            seed=None if seed is None else int(seed)
        )

        if not isinstance(reset_result, tuple) or len(reset_result) != 2:
            raise ValueError("environment.reset() must return (observation, info).")

        observation, info = reset_result

        if not isinstance(info, Mapping):
            raise TypeError("reset info must be a mapping.")

        total_reward = 0.0
        total_steps = 0
        terminated = False
        truncated = False

        while True:
            action = policy(observation)
            step_result = self.environment.step(action)

            if not isinstance(step_result, tuple) or len(step_result) != 5:
                raise ValueError(
                    "environment.step() must return five values: "
                    "(observation, reward, terminated, truncated, info)."
                )

            (
                next_observation,
                reward,
                environment_terminated,
                environment_truncated,
                step_info,
            ) = step_result

            if isinstance(reward, bool) or not isinstance(reward, Real):
                raise TypeError("environment reward must be a real number.")

            if not math.isfinite(float(reward)):
                raise ValueError("environment reward must be finite.")

            if not isinstance(environment_terminated, bool):
                raise TypeError("terminated must be a boolean.")

            if not isinstance(environment_truncated, bool):
                raise TypeError("truncated must be a boolean.")

            if not isinstance(step_info, Mapping):
                raise TypeError("step info must be a mapping.")

            total_reward += float(reward)
            total_steps += 1
            observation = next_observation
            info = step_info

            terminated = environment_terminated
            truncated = environment_truncated

            if terminated or truncated:
                break

            if max_steps is not None and total_steps >= max_steps:
                truncated = True
                break

        return EpisodeResult(
            total_reward=total_reward,
            total_steps=total_steps,
            terminated=terminated,
            truncated=truncated,
            final_observation=observation,
            final_info=MappingProxyType(dict(info)),
        )

    def close(self) -> None:
        """Close the environment once and prevent further episodes."""

        if self._closed:
            return

        self._closed = True
        self.environment.close()

    def __enter__(self) -> "EnvironmentRunner":
        if self._closed:
            raise RuntimeError("Cannot enter a closed environment runner.")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.close()
        return False
