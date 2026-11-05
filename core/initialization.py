from core.registry import ArchitectureRegistry, architecture_registry

from core.architectures.transformer import TransformerArchitecture
from core.architectures.rnn import RNNArchitecture
from core.architectures.lstm import LSTMArchitecture
from core.architectures.gru import GRUArchitecture
from core.architectures.mamba import MambaArchitecture


BUILTIN_ARCHITECTURES = (
    TransformerArchitecture,
    RNNArchitecture,
    LSTMArchitecture,
    GRUArchitecture,
    MambaArchitecture,
)


def register_builtin_architectures(
    registry: ArchitectureRegistry = architecture_registry,
) -> None:
    """Register Agron's built-in architectures exactly once."""

    for architecture in BUILTIN_ARCHITECTURES:
        name = architecture.architecture_name

        if not registry.is_registered(name):
            registry.register(name, architecture)


def initialize_architecture_registry() -> ArchitectureRegistry:
    """Initialize and return the shared architecture registry."""

    register_builtin_architectures()
    return architecture_registry
