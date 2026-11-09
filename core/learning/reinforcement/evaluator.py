"""Deterministic evaluation for supported Agron reinforcement agents."""

from numbers import Integral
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
from core.learning.reinforcement.interfaces import EnvironmentInterface
from core.learning.reinforcement.environment_runner import (
    EnvironmentRunner,
    EpisodeResult,
)


def _validate_seed(seed: Any) -> int | None:
    if seed is None:
        return None

    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise TypeError("seed must be an integer or None.")

    return int(seed)


def _validate_agent(
    agent: ReinforcementAgentInterface,
) -> None:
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


class ReinforcementEvaluator:
    """
    Evaluate a supported agent without performing learning or exploration decay.

    The evaluator reuses EnvironmentRunner validation and does not close the
    environment unless close() is explicitly called.
    """

    def __init__(
        self,
        environment: EnvironmentInterface,
        agent: ReinforcementAgentInterface,
    ) -> None:
        if not isinstance(environment, EnvironmentInterface):
            raise TypeError(
                "environment must implement EnvironmentInterface."
            )

        _validate_agent(agent)

        self.agent = agent
        self.runner = EnvironmentRunner(environment)

    @property
    def environment(self) -> EnvironmentInterface:
        return self.runner.environment

    @property
    def is_closed(self) -> bool:
        return self.runner.is_closed

    def evaluate_episode(
        self,
        seed: int | None = None,
        max_steps: int | None = None,
    ) -> EpisodeResult:
        """Run one deterministic episode without updating the agent."""

        return self.runner.run_episode(
            policy=lambda observation: self.agent.select_action(
                observation,
                deterministic=True,
            ),
            seed=_validate_seed(seed),
            max_steps=max_steps,
        )

    def evaluate(
        self,
        episodes: int,
        seed: int | None = None,
        max_steps: int | None = None,
    ) -> tuple[EpisodeResult, ...]:
        """Evaluate a fixed number of episodes using consecutive seeds."""

        if isinstance(episodes, bool) or not isinstance(episodes, Integral):
            raise TypeError("episodes must be a positive integer.")

        if episodes <= 0:
            raise ValueError("episodes must be greater than zero.")

        initial_seed = _validate_seed(seed)
        results = []

        for index in range(int(episodes)):
            episode_seed = (
                None if initial_seed is None else initial_seed + index
            )
            results.append(
                self.evaluate_episode(
                    seed=episode_seed,
                    max_steps=max_steps,
                )
            )

        return tuple(results)

    def close(self) -> None:
        """Explicitly close the underlying environment."""

        self.runner.close()

    def __enter__(self) -> "ReinforcementEvaluator":
        self.runner.__enter__()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        return self.runner.__exit__(exc_type, exc_value, traceback)
