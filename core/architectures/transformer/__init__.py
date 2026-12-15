
from core.architectures.transformer.architecture import TransformerArchitecture
from core.architectures.transformer.config import ModelConfig
from core.architectures.transformer.model import AgronTransformer
from core.registry import architecture_registry


def register_transformer() -> None:
    """Register the Transformer architecture with Agron."""

    name = TransformerArchitecture.architecture_name

    if not architecture_registry.is_registered(name):
        architecture_registry.register(
            name,
            TransformerArchitecture,
        )


__all__ = [
    "AgronTransformer",
    "ModelConfig",
    "TransformerArchitecture",
    "register_transformer",
]
