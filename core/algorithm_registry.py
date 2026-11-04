from typing import Any, Callable

from torch import nn

from core.interfaces import AlgorithmInterface


AlgorithmBuilder = Callable[[], AlgorithmInterface]


class AlgorithmRegistry:
    """Central registry for Agron 2.0 learning algorithms."""

    def __init__(self):
        self._algorithms: dict[str, AlgorithmBuilder] = {}

    def register(
        self,
        name: str,
        builder: AlgorithmBuilder
    ) -> None:
        """Register an algorithm class."""

        if not isinstance(name, str):
            raise TypeError("Algorithm name must be a string.")

        name = name.strip().lower()

        if not name:
            raise ValueError("Algorithm name cannot be empty.")

        if not isinstance(builder, type):
            raise TypeError(
                "Algorithm builder must be an algorithm class."
            )

        if not issubclass(builder, AlgorithmInterface):
            raise TypeError(
                "Algorithm must inherit AlgorithmInterface."
            )

        if name in self._algorithms:
            raise ValueError(
                f"Algorithm '{name}' is already registered."
            )

        self._algorithms[name] = builder

    def get(self, name: str) -> AlgorithmInterface:
        """Retrieve an algorithm instance by name."""

        if not isinstance(name, str):
            raise TypeError("Algorithm name must be a string.")

        name = name.strip().lower()

        if name not in self._algorithms:
            available = ", ".join(self.list_algorithms()) or "None"

            raise KeyError(
                f"Algorithm '{name}' not found. "
                f"Available algorithms: {available}"
            )

        return self._algorithms[name]()

    def build_algorithm(
        self,
        name: str,
        model: nn.Module,
        config: Any
    ) -> Any:
        """Build an algorithm component using a model and config."""

        if not isinstance(model, nn.Module):
            raise TypeError("model must be a PyTorch nn.Module.")

        algorithm = self.get(name)
        return algorithm.build(model, config)

    def list_algorithms(self) -> list[str]:
        """Return all registered algorithm names."""

        return sorted(self._algorithms.keys())

    def is_registered(self, name: str) -> bool:
        """Check whether an algorithm is registered."""

        if not isinstance(name, str):
            return False

        return name.strip().lower() in self._algorithms

    def unregister(self, name: str) -> None:
        """Remove an algorithm registration."""

        if not isinstance(name, str):
            raise TypeError("Algorithm name must be a string.")

        name = name.strip().lower()

        if name not in self._algorithms:
            raise KeyError(
                f"Algorithm '{name}' is not registered."
            )

        del self._algorithms[name]


# Shared registry used by Agron 2.0.
algorithm_registry = AlgorithmRegistry()
