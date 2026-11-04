
from typing import Any, Callable

from torch import nn

from core.interfaces import ArchitectureInterface


ArchitectureBuilder = Callable[[], ArchitectureInterface]


class ArchitectureRegistry:
    """Central registry for Agron 2.0 neural architectures."""

    def __init__(self):
        self._architectures: dict[str, ArchitectureBuilder] = {}

    def register(
        self,
        name: str,
        builder: ArchitectureBuilder
    ) -> None:
        """Register an architecture builder."""

        name = name.strip().lower()

        if not name:
            raise ValueError("Architecture name cannot be empty.")

        if not isinstance(builder, type):
            raise TypeError(
                "Architecture builder must be an architecture class."
            )

        if not issubclass(builder, ArchitectureInterface):
            raise TypeError(
                "Architecture must inherit ArchitectureInterface."
            )

        if name in self._architectures:
            raise ValueError(
                f"Architecture '{name}' is already registered."
            )

        self._architectures[name] = builder

    def get(self, name: str) -> ArchitectureInterface:
        """Retrieve an architecture instance by name."""

        name = name.strip().lower()

        if name not in self._architectures:
            available = ", ".join(self.list_architectures()) or "None"

            raise KeyError(
                f"Architecture '{name}' not found. "
                f"Available architectures: {available}"
            )

        return self._architectures[name]()

    def build_model(self, name: str, config: Any) -> nn.Module:
        """Build a model using a registered architecture."""

        architecture = self.get(name)
        architecture.validate_config(config)

        model = architecture.build_model(config)

        if not isinstance(model, nn.Module):
            raise TypeError(
                f"Architecture '{name}' did not return a PyTorch model."
            )

        return model

    def list_architectures(self) -> list[str]:
        """Return all registered architecture names."""

        return sorted(self._architectures.keys())

    def is_registered(self, name: str) -> bool:
        """Check whether an architecture is registered."""

        return name.strip().lower() in self._architectures

    def unregister(self, name: str) -> None:
        """Remove an architecture registration."""

        name = name.strip().lower()

        if name not in self._architectures:
            raise KeyError(
                f"Architecture '{name}' is not registered."
            )

        del self._architectures[name]


# Shared registry used by Agron 2.0.
architecture_registry = ArchitectureRegistry()
