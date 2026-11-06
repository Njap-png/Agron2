from core.registry import ArchitectureRegistry, architecture_registry

from core.architectures.transformer import TransformerArchitecture
from core.architectures.rnn import RNNArchitecture
from core.architectures.lstm import LSTMArchitecture
from core.architectures.gru import GRUArchitecture
from core.architectures.mamba import MambaArchitecture
from core.architectures.moe import MoEArchitecture
from core.architectures.cnn import CNNArchitecture
from core.architectures.gnn import GNNArchitecture
from core.architectures.rwkv import RWKVArchitecture
from core.architectures.retnet import RetNetArchitecture
from core.architectures.hyena import HyenaArchitecture
from core.architectures.s4 import S4Architecture
from core.architectures.diffusion import DiffusionArchitecture
from core.architectures.autoencoder import (
    AutoencoderArchitecture,
    VAEArchitecture,
)

from core.architectures.hybrid import HybridArchitecture

from core.architectures.sequence_autoencoder import (
    SequenceAutoencoderArchitecture,
    SequenceVAEArchitecture,
)


BUILTIN_ARCHITECTURES = (
    TransformerArchitecture,
    RNNArchitecture,
    LSTMArchitecture,
    GRUArchitecture,
    MambaArchitecture,
    MoEArchitecture,
    CNNArchitecture,
    GNNArchitecture,
    RWKVArchitecture,
    RetNetArchitecture,
    HyenaArchitecture,
    S4Architecture,
    DiffusionArchitecture,
    AutoencoderArchitecture,
    VAEArchitecture,
    SequenceAutoencoderArchitecture,
    SequenceVAEArchitecture,
    HybridArchitecture,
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
