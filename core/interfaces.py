from abc import ABC, abstractmethod
from typing import Any, Optional

import torch
from torch import nn


class ArchitectureInterface(ABC):
    """Common interface for every Agron neural architecture."""

    architecture_name: str = "base"

    @abstractmethod
    def build_model(self, config: Any) -> nn.Module:
        """Build and return a PyTorch model."""
        raise NotImplementedError

    @abstractmethod
    def validate_config(self, config: Any) -> None:
        """Check whether the configuration supports this architecture."""
        raise NotImplementedError


class AlgorithmInterface(ABC):
    """Common interface for trainable algorithms."""

    algorithm_name: str = "base"

    @abstractmethod
    def build(self, model: nn.Module, config: Any) -> Any:
        """Create the algorithm component, such as an optimizer."""
        raise NotImplementedError


class AgentInterface(ABC):
    """Common interface for Agron's autonomous agents."""

    agent_name: str = "base"

    @abstractmethod
    def execute(self, task: dict[str, Any]) -> dict[str, Any]:
        """Execute a task and return a structured result."""
        raise NotImplementedError


class MemoryInterface(ABC):
    """Common interface for Agron's memory systems."""

    memory_name: str = "base"

    @abstractmethod
    def store(self, key: str, value: Any) -> None:
        """Store information."""
        raise NotImplementedError

    @abstractmethod
    def retrieve(self, key: str) -> Optional[Any]:
        """Retrieve information, or return None if unavailable."""
        raise NotImplementedError


class EvaluationInterface(ABC):
    """Common interface for model evaluation."""

    evaluator_name: str = "base"

    @abstractmethod
    def evaluate(
        self,
        model: nn.Module,
        data: Any
    ) -> dict[str, float]:
        """Evaluate a model and return numerical metrics."""
        raise NotImplementedError


class ImprovementInterface(ABC):
    """Common interface for Agron's recursive improvement engine."""

    improvement_name: str = "base"

    @abstractmethod
    def inspect(self) -> dict[str, Any]:
        """Inspect the current system and identify possible improvements."""
        raise NotImplementedError

    @abstractmethod
    def propose(self) -> list[dict[str, Any]]:
        """Generate candidate improvements."""
        raise NotImplementedError

    @abstractmethod
    def validate(self, proposal: dict[str, Any]) -> bool:
        """Check whether a proposed improvement passes validation."""
        raise NotImplementedError


class ModelOutput:
    """Standard output container for Agron model modules."""

    def __init__(
        self,
        logits: torch.Tensor,
        hidden_states: Optional[torch.Tensor] = None,
        auxiliary_loss: Optional[torch.Tensor] = None,
    ):
        if not isinstance(logits, torch.Tensor):
            raise TypeError("logits must be a PyTorch tensor.")

        if logits.ndim != 3:
            raise ValueError(
                "logits must have shape [batch, sequence, vocabulary]."
            )

        if hidden_states is not None:
            if not isinstance(hidden_states, torch.Tensor):
                raise TypeError("hidden_states must be a PyTorch tensor.")

        if auxiliary_loss is not None:
            if not isinstance(auxiliary_loss, torch.Tensor):
                raise TypeError(
                    "auxiliary_loss must be a PyTorch tensor or None."
                )

            if auxiliary_loss.numel() != 1:
                raise ValueError(
                    "auxiliary_loss must contain exactly one element."
                )

        self.logits = logits
        self.hidden_states = hidden_states
        self.auxiliary_loss = auxiliary_loss

    def to_dict(self) -> dict[str, Optional[torch.Tensor]]:
        return {
            "logits": self.logits,
            "hidden_states": self.hidden_states,
            "auxiliary_loss": self.auxiliary_loss,
        }


class SequenceEncoderInterface(ABC):
    """
    Common interface for neural networks that encode token sequences.

    Every compatible encoder must return hidden representations
    with shape [batch, sequence, hidden_dimension].
    """

    architecture_name: str = "sequence_encoder"

    @abstractmethod
    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Convert token IDs into hidden representations."""
        raise NotImplementedError

    @property
    @abstractmethod
    def output_dimension(self) -> int:
        """Return the hidden representation dimension."""
        raise NotImplementedError


class BaseLearningAlgorithmInterface(ABC):
    """Common parent interface for all learning algorithms."""

    learning_algorithm_name: str = "base"


class LearningAlgorithmInterface(BaseLearningAlgorithmInterface):
    """Interface for algorithms that train or adapt neural models."""

    @abstractmethod
    def train_step(
        self,
        model: nn.Module,
        batch: dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
    ) -> dict[str, float]:
        """
        Perform one learning step.

        Return numerical metrics such as loss.
        """
        raise NotImplementedError
