
from typing import Any

from torch import nn

from core.interfaces import ArchitectureInterface
from core.architectures.transformer.config import ModelConfig
from core.architectures.transformer.model import AgronTransformer


class TransformerArchitecture(ArchitectureInterface):
    """Adapter connecting AgronTransformer to Agron's architecture system."""

    architecture_name = "decoder_transformer"

    def validate_config(self, config: Any) -> None:
        """Validate the primary model config before constructing any layers."""
        if isinstance(config, ModelConfig):
            return
        ModelConfig.from_mapping(config)

    def build_model(self, config: Any) -> nn.Module:
        """Build the primary decoder model from the typed config contract."""
        model_config = (
            config if isinstance(config, ModelConfig)
            else ModelConfig.from_mapping(config)
        )
        return AgronTransformer(**model_config.to_dict())
