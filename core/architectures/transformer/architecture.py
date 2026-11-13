
from typing import Any

from torch import nn

from core.interfaces import ArchitectureInterface
from core.architectures.transformer.model import AgronTransformer


class TransformerArchitecture(ArchitectureInterface):
    """Adapter connecting AgronTransformer to Agron's architecture system."""

    architecture_name = "decoder_transformer"

    def validate_config(self, config: Any) -> None:
        required = [
            "vocab_size",
            "context_length",
            "d_model",
            "n_layers",
            "n_heads",
            "d_ff",
        ]

        for key in required:
            if isinstance(config, dict):
                value = config.get(key)
            else:
                value = config.get(key)

            if value is None:
                raise ValueError(
                    f"Missing Transformer configuration: {key}"
                )

            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(
                    f"Configuration '{key}' must be a positive integer."
                )

        d_model = config.get("d_model")
        n_heads = config.get("n_heads")

        if d_model % n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads."
            )

    def build_model(self, config: Any) -> nn.Module:
        self.validate_config(config)

        return AgronTransformer(
            vocab_size=config.get("vocab_size"),
            context_length=config.get("context_length"),
            d_model=config.get("d_model"),
            n_layers=config.get("n_layers"),
            n_heads=config.get("n_heads"),
            d_ff=config.get("d_ff"),
            dropout=config.get("dropout", 0.1),
            layer_norm_eps=config.get("layer_norm_eps", 1e-5),
            tie_embeddings=config.get("tie_embeddings", True),
            activation=config.get("activation", "silu"),
            normalization=config.get("normalization", "layernorm"),
            use_bias=config.get("use_bias", True),
            activation_checkpointing=config.get("activation_checkpointing", False),
            initializer_range=config.get("initializer_range", 0.02),
        )
