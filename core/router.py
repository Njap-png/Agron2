from typing import Any

from torch import nn

from core.registry import ArchitectureRegistry, architecture_registry
from core.initialization import initialize_architecture_registry


class ArchitectureRouter:
    """Routes tasks to registered neural architectures."""

    def __init__(
        self,
        registry: ArchitectureRegistry = architecture_registry,
        default_architecture: str = "decoder_transformer",
    ):
        self.registry = registry
        self.default_architecture = default_architecture.strip().lower()

    def select_architecture(self, task: dict[str, Any]) -> str:
        if not isinstance(task, dict):
            raise TypeError("Task must be a dictionary.")

        requested = task.get("architecture")

        if requested is None:
            requested = self.default_architecture

        if not isinstance(requested, str) or not requested.strip():
            raise ValueError("Architecture name must be a non-empty string.")

        requested = requested.strip().lower()

        if not self.registry.is_registered(requested):
            available = self.registry.list_architectures()
            raise ValueError(
                f"Architecture '{requested}' is not registered. "
                f"Available architectures: {available}"
            )

        return requested

    def route(self, task: dict[str, Any], config: Any) -> nn.Module:
        architecture_name = self.select_architecture(task)
        return self.registry.build_model(architecture_name, config)

    def get_available_architectures(self) -> list[str]:
        return self.registry.list_architectures()

    def set_default_architecture(self, name: str) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Default architecture name cannot be empty.")

        name = name.strip().lower()

        if not self.registry.is_registered(name):
            raise ValueError(
                f"Cannot set '{name}' as default because it is not registered."
            )

        self.default_architecture = name


# Register built-in architectures before creating the shared router.
initialize_architecture_registry()

architecture_router = ArchitectureRouter()
