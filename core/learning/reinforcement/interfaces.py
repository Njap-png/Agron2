"""Core interfaces for reinforcement learning environments."""

from abc import ABC, abstractmethod
from typing import Any


class EnvironmentInterface(ABC):
    """
    Standard interface for reinforcement learning environments.

    Environments expose observations, accept actions and return
    rewards together with episode termination information.
    """

    @abstractmethod
    def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        """Reset the environment and return the initial observation and info."""
        raise NotImplementedError

    @abstractmethod
    def step(
        self,
        action: Any,
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """
        Apply an action.

        Returns:
            observation, reward, terminated, truncated, info
        """
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Release any resources used by the environment."""
        raise NotImplementedError
