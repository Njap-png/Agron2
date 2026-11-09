"""Common interface for reinforcement-learning agents."""

from abc import ABC, abstractmethod
from typing import Any

from core.learning.reinforcement.transitions import Transition


class ReinforcementAgentInterface(ABC):
    """Contract implemented by reinforcement-learning agent adapters."""

    agent_name: str = "reinforcement_agent"

    @property
    @abstractmethod
    def is_configured(self) -> bool:
        """Return whether the underlying algorithm is ready."""
        raise NotImplementedError

    @abstractmethod
    def select_action(
        self,
        observation: Any,
        deterministic: bool = False,
    ) -> Any:
        """Select an action for the current observation."""
        raise NotImplementedError

    @abstractmethod
    def observe(
        self,
        transition: Transition,
        **context: Any,
    ) -> None:
        """Record an environment transition."""
        raise NotImplementedError

    @abstractmethod
    def learn(self) -> dict[str, float] | None:
        """Perform an available learning update."""
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        """Reset temporary episode or rollout state."""
        raise NotImplementedError
