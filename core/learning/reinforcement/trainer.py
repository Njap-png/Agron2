"""Training lifecycle for supported Agron reinforcement-learning agents."""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any

from core.learning.reinforcement.agents.base import (
    ReinforcementAgentInterface,
)
from core.learning.reinforcement.agents.tabular import TabularAgent
from core.learning.reinforcement.agents.dqn import DQNAgent
from core.learning.reinforcement.agents.reinforce import REINFORCEAgent
from core.learning.reinforcement.dqn import DQN
from core.learning.reinforcement.q_learning import QLearning
from core.learning.reinforcement.sarsa import SARSA
from core.learning.reinforcement.transitions import Transition
from core.learning.reinforcement.interfaces import EnvironmentInterface
from core.learning.reinforcement.environment_runner import EpisodeResult

from core.monitoring import get_logger

logger = get_logger("agron.learning.reinforcement.trainer")


@dataclass(frozen=True, slots=True)
class TrainingEpisodeResult:
    """Statistics and learning metrics from one training episode."""

    episode: EpisodeResult
    learning_metrics: tuple[Mapping[str, float], ...]
    epsilon: float | None


def _validate_positive_integer(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a positive integer.")

    if value <= 0:
        raise ValueError(f"{name} must be greater than zero.")

    return int(value)


def _validate_seed(seed: Any) -> int | None:
    if seed is None:
        return None

    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise TypeError("seed must be an integer or None.")

    return int(seed)


def _validate_max_steps(max_steps: Any) -> int | None:
    if max_steps is None:
        return None

    return _validate_positive_integer("max_steps", max_steps)


def _validate_supported_agent(
    environment: EnvironmentInterface,
    agent: ReinforcementAgentInterface,
) -> None:
    if not isinstance(environment, EnvironmentInterface):
        raise TypeError(
            "environment must implement EnvironmentInterface."
        )

    if not isinstance(agent, ReinforcementAgentInterface):
        raise TypeError(
            "agent must implement ReinforcementAgentInterface."
        )

    supported = (
        isinstance(agent, TabularAgent)
        and isinstance(agent.algorithm, (QLearning, SARSA))
    ) or isinstance(agent, (DQNAgent, REINFORCEAgent))

    if not supported:
        raise TypeError(
            "Supported agents are TabularAgent with QLearning or SARSA, "
            "DQNAgent, and REINFORCEAgent."
        )

    if not agent.is_configured:
        raise RuntimeError(
            "The reinforcement-learning agent must be configured before use."
        )


def _validate_reset_result(result: Any) -> tuple[Any, Mapping[str, Any]]:
    if not isinstance(result, tuple) or len(result) != 2:
        raise ValueError(
            "environment.reset() must return (observation, info)."
        )

    observation, info = result

    if not isinstance(info, Mapping):
        raise TypeError("reset info must be a mapping.")

    return observation, info


def _validate_step_result(
    result: Any,
) -> tuple[Any, float, bool, bool, Mapping[str, Any]]:
    if not isinstance(result, tuple) or len(result) != 5:
        raise ValueError(
            "environment.step() must return five values: "
            "(observation, reward, terminated, truncated, info)."
        )

    observation, reward, terminated, truncated, info = result

    if isinstance(reward, bool) or not isinstance(reward, Real):
        raise TypeError("environment reward must be a real number.")

    reward = float(reward)

    if not math.isfinite(reward):
        raise ValueError("environment reward must be finite.")

    if not isinstance(terminated, bool):
        raise TypeError("terminated must be a boolean.")

    if not isinstance(truncated, bool):
        raise TypeError("truncated must be a boolean.")

    if not isinstance(info, Mapping):
        raise TypeError("step info must be a mapping.")

    return observation, reward, terminated, truncated, info


class ReinforcementTrainer:
    """
    Train supported reinforcement-learning agents in an environment.

    The trainer does not configure agents or close environments. The caller
    owns environment lifecycle and must configure neural agents beforehand.
    """

    def __init__(
        self,
        environment: EnvironmentInterface,
        agent: ReinforcementAgentInterface,
        max_steps: int | None = None,
    ) -> None:
        _validate_supported_agent(environment, agent)

        self.environment = environment
        self.agent = agent
        self.max_steps = _validate_max_steps(max_steps)

    def train_episode(
        self,
        seed: int | None = None,
        max_steps: int | None = None,
    ) -> TrainingEpisodeResult:
        """Train one episode with lifecycle logging."""

        logger.debug(
            "Starting reinforcement episode (seed=%s, max_steps=%s).",
            seed,
            max_steps,
        )

        try:
            result = self._train_episode(
                seed=seed,
                max_steps=max_steps,
            )
        except Exception:
            logger.exception(
                "Reinforcement episode failed (seed=%s).",
                seed,
            )
            raise

        logger.info(
            "Reinforcement episode completed: reward=%s, steps=%s, "
            "terminated=%s, truncated=%s.",
            result.episode.total_reward,
            result.episode.total_steps,
            result.episode.terminated,
            result.episode.truncated,
        )
        return result

    def _train_episode(
        self,
        seed: int | None = None,
        max_steps: int | None = None,
    ) -> TrainingEpisodeResult:
        """Train on one episode and return its statistics."""

        seed = _validate_seed(seed)
        step_limit = (
            self.max_steps
            if max_steps is None
            else _validate_max_steps(max_steps)
        )

        observation, info = _validate_reset_result(
            self.environment.reset(seed=seed)
        )

        total_reward = 0.0
        total_steps = 0
        terminated = False
        truncated = False
        metrics: list[Mapping[str, float]] = []

        is_sarsa = (
            isinstance(self.agent, TabularAgent)
            and isinstance(self.agent.algorithm, SARSA)
        )
        is_q_learning = (
            isinstance(self.agent, TabularAgent)
            and isinstance(self.agent.algorithm, QLearning)
        )
        is_reinforce = isinstance(self.agent, REINFORCEAgent)

        # SARSA selects its first action before entering the interaction loop.
        current_action = (
            self.agent.select_action(observation)
            if is_sarsa
            else None
        )

        reinforce_episode_completed = False
        try:
            while True:
                action = (
                    current_action
                    if is_sarsa
                    else self.agent.select_action(observation)
                )

                (
                    next_observation,
                    reward,
                    environment_terminated,
                    environment_truncated,
                    info,
                ) = _validate_step_result(
                    self.environment.step(action)
                )

                total_reward += reward
                if not math.isfinite(total_reward):
                    raise ValueError("Episode total reward must remain finite.")

                total_steps += 1
                terminated = environment_terminated
                truncated = environment_truncated

                # A trainer-imposed limit is a truncation, not a termination.
                if (
                    not terminated
                    and not truncated
                    and step_limit is not None
                    and total_steps >= step_limit
                ):
                    truncated = True

                transition = Transition(
                    state=observation,
                    action=action,
                    reward=reward,
                    next_state=next_observation,
                    terminated=terminated,
                    truncated=truncated,
                )

                if is_reinforce:
                    if terminated:
                        self.agent.observe(transition)
                        reinforce_episode_completed = True
                        result = self.agent.learn()
                        if result is not None:
                            metrics.append(MappingProxyType(dict(result)))
                    elif truncated:
                        # REINFORCE requires a complete episode for Monte Carlo returns.
                        self.agent.discard_episode()
                    else:
                        self.agent.observe(transition)

                elif is_q_learning:
                    context = (
                        {}
                        if terminated
                        else {"next_actions": self.agent.actions}
                    )
                    self.agent.observe(transition, **context)
                    result = self.agent.learn()
                    if result is not None:
                        metrics.append(MappingProxyType(dict(result)))

                elif is_sarsa:
                    # A truncated transition still bootstraps, so select its
                    # next action too. Reuse it only if another environment
                    # step is actually taken.
                    next_action = (
                        None
                        if terminated
                        else self.agent.select_action(next_observation)
                    )
                    context = (
                        {}
                        if terminated
                        else {"next_action": next_action}
                    )
                    self.agent.observe(transition, **context)
                    result = self.agent.learn()
                    if result is not None:
                        metrics.append(MappingProxyType(dict(result)))
                    current_action = next_action

                else:
                    # DQN stores both termination flags and learns from replay.
                    self.agent.observe(transition)
                    result = self.agent.learn()
                    if result is not None:
                        metrics.append(MappingProxyType(dict(result)))

                observation = next_observation

                if terminated or truncated:
                    break
        except Exception:
            if is_reinforce and not reinforce_episode_completed:
                self.agent.discard_episode()
            raise

        # Only the epsilon-greedy agents expose episode-level decay.
        if isinstance(self.agent, (TabularAgent, DQNAgent)):
            self.agent.end_episode()

        epsilon = getattr(self.agent.algorithm, "epsilon", None)
        if epsilon is not None:
            epsilon = float(epsilon)

        episode = EpisodeResult(
            total_reward=total_reward,
            total_steps=total_steps,
            terminated=terminated,
            truncated=truncated,
            final_observation=observation,
            final_info=MappingProxyType(dict(info)),
        )

        return TrainingEpisodeResult(
            episode=episode,
            learning_metrics=tuple(metrics),
            epsilon=epsilon,
        )

    def train(
        self,
        episodes: int,
        seed: int | None = None,
        max_steps: int | None = None,
    ) -> tuple[TrainingEpisodeResult, ...]:
        """Train multiple episodes with batch lifecycle logging."""

        logger.debug(
            "Starting reinforcement training batch "
            "(episodes=%s, seed=%s, max_steps=%s).",
            episodes,
            seed,
            max_steps,
        )

        try:
            results = self._train(
                episodes=episodes,
                seed=seed,
                max_steps=max_steps,
            )
        except Exception:
            logger.exception(
                "Reinforcement training batch failed (episodes=%s).",
                episodes,
            )
            raise

        total_reward = sum(
            result.episode.total_reward
            for result in results
        )

        logger.info(
            "Reinforcement training batch completed: "
            "episodes=%s, total_reward=%s.",
            len(results),
            total_reward,
        )
        return results

    def _train(
        self,
        episodes: int,
        seed: int | None = None,
        max_steps: int | None = None,
    ) -> tuple[TrainingEpisodeResult, ...]:
        """
        Train for a fixed number of episodes.

        When seed is supplied, episode seeds are seed, seed + 1, and so on.
        """

        episode_count = _validate_positive_integer("episodes", episodes)
        initial_seed = _validate_seed(seed)

        results = []

        for index in range(episode_count):
            episode_seed = (
                None if initial_seed is None else initial_seed + index
            )
            results.append(
                self.train_episode(
                    seed=episode_seed,
                    max_steps=max_steps,
                )
            )

        return tuple(results)
