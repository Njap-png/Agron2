from collections.abc import Mapping
from typing import Any, Optional

from torch import nn

from core.initialization import initialize_architecture_registry
from core.monitoring import get_logger
from core.registry import ArchitectureRegistry, architecture_registry


logger = get_logger("agron.core.model")


class AgronModel(nn.Module):
    """
    Central PyTorch model interface for Agron 2.0.

    Builds a registered architecture and delegates its forward pass
    without changing its architecture-specific inputs or outputs.
    """

    def __init__(
        self,
        config: Any,
        architecture: Optional[str] = None,
        registry: Optional[ArchitectureRegistry] = None,
    ):
        super().__init__()

        if isinstance(config, Mapping):
            settings = dict(config)
        elif isinstance(getattr(config, "settings", None), Mapping):
            settings = dict(config.settings)
        else:
            raise TypeError(
                "config must be a dictionary or an AgronConfig-like object."
            )

        selected_architecture = (
            settings.get("architecture")
            if architecture is None
            else architecture
        )

        if not isinstance(selected_architecture, str):
            raise ValueError(
                "A valid architecture name must be provided in config "
                "or through the architecture argument."
            )

        selected_architecture = selected_architecture.strip().lower()

        if not selected_architecture:
            raise ValueError("Architecture name cannot be empty.")

        self.config = settings
        self.architecture_name = selected_architecture

        logger.debug(
            "Initializing Agron model with architecture '%s'.",
            self.architecture_name,
        )

        if registry is None:
            initialize_architecture_registry()
            registry = architecture_registry

        if not isinstance(registry, ArchitectureRegistry):
            raise TypeError(
                "registry must be an ArchitectureRegistry instance."
            )

        self.registry = registry

        try:
            self.model = self.registry.build_model(
                self.architecture_name,
                self.config,
            )
        except Exception:
            logger.exception(
                "Failed to build Agron architecture '%s'.",
                self.architecture_name,
            )
            raise

        parameter_count = sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

        logger.info(
            "Agron architecture '%s' initialized successfully "
            "with %s parameters.",
            self.architecture_name,
            parameter_count,
        )

    def forward(self, *args, **kwargs):
        """Delegate the forward pass to the selected architecture."""
        return self.model(*args, **kwargs)

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Count model parameters, optionally including frozen parameters."""
        return sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if not trainable_only or parameter.requires_grad
        )

    @property
    def underlying_model(self) -> nn.Module:
        """Return the actual architecture implementation."""
        return self.model

    def get_architecture_name(self) -> str:
        """Return the selected architecture name."""
        return self.architecture_name
