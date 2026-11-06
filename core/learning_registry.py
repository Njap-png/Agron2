from typing import Any, Callable

from torch import nn

from core.interfaces import (
    BaseLearningAlgorithmInterface,
    LearningAlgorithmInterface,
)


LearningAlgorithmBuilder = Callable[[], BaseLearningAlgorithmInterface]


class LearningAlgorithmRegistry:
    """Registry for Agron's learning methods."""

    def __init__(self):
        self._algorithms: dict[str, LearningAlgorithmBuilder] = {}

    def register(
        self,
        name: str,
        builder: LearningAlgorithmBuilder,
    ) -> None:
        if not isinstance(name, str):
            raise TypeError("Learning algorithm name must be a string.")

        name = name.strip().lower()

        if not name:
            raise ValueError("Learning algorithm name cannot be empty.")

        if not isinstance(builder, type):
            raise TypeError("Builder must be a learning algorithm class.")

        if not issubclass(builder, BaseLearningAlgorithmInterface):
            raise TypeError(
                "Learning algorithm must inherit "
                "BaseLearningAlgorithmInterface."
            )

        if name in self._algorithms:
            raise ValueError(
                f"Learning algorithm '{name}' is already registered."
            )

        self._algorithms[name] = builder

    def get(self, name: str) -> BaseLearningAlgorithmInterface:
        if not isinstance(name, str):
            raise TypeError("Learning algorithm name must be a string.")

        name = name.strip().lower()

        if name not in self._algorithms:
            available = ", ".join(self.list_algorithms()) or "None"
            raise KeyError(
                f"Learning algorithm '{name}' not found. "
                f"Available algorithms: {available}"
            )

        return self._algorithms[name]()

    def build_algorithm(
        self,
        name: str,
    ) -> BaseLearningAlgorithmInterface:
        return self.get(name)

    def run_step(
        self,
        name: str,
        model: nn.Module,
        batch: dict[str, Any],
        optimizer: Any,
    ) -> dict[str, float]:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a PyTorch nn.Module.")

        algorithm = self.get(name)

        if not isinstance(algorithm, LearningAlgorithmInterface):
            raise TypeError(
                f"Learning algorithm '{name}' does not support "
                "neural model training through run_step()."
            )

        return algorithm.train_step(
            model=model,
            batch=batch,
            optimizer=optimizer,
        )

    def list_algorithms(self) -> list[str]:
        return sorted(self._algorithms.keys())

    def is_registered(self, name: str) -> bool:
        if not isinstance(name, str):
            return False

        return name.strip().lower() in self._algorithms

    def unregister(self, name: str) -> None:
        if not isinstance(name, str):
            raise TypeError("Learning algorithm name must be a string.")

        name = name.strip().lower()

        if name not in self._algorithms:
            raise KeyError(
                f"Learning algorithm '{name}' is not registered."
            )

        del self._algorithms[name]


learning_algorithm_registry = LearningAlgorithmRegistry()
