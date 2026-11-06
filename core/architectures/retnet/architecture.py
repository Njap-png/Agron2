import math

from core.interfaces import ArchitectureInterface
from core.architectures.retnet.model import AgronRetNet


class RetNetArchitecture(ArchitectureInterface):
    """Registry adapter for the Agron RetNet-inspired architecture."""

    architecture_name = "retnet"

    def validate_config(self, config):
        if not isinstance(config, dict):
            raise ValueError("config must be a dictionary.")

        required = ("vocab_size", "d_model")

        for key in required:
            value = config.get(key)

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(
                    f"{key} must be a positive integer."
                )

        integer_options = {
            "context_length": 512,
            "n_layers": 4,
            "n_heads": 6,
            "d_ff": config["d_model"] * 4,
        }

        for key, default in integer_options.items():
            value = config.get(key, default)

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(
                    f"{key} must be a positive integer."
                )

        n_heads = config.get("n_heads", 6)

        if config["d_model"] % n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads."
            )

        dropout = config.get("dropout", 0.1)

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not math.isfinite(dropout)
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError(
                "dropout must be a finite number in [0, 1)."
            )

        eps = config.get("layer_norm_eps", 1e-5)

        if (
            isinstance(eps, bool)
            or not isinstance(eps, (int, float))
            or not math.isfinite(eps)
            or eps <= 0.0
        ):
            raise ValueError(
                "layer_norm_eps must be a positive finite number."
            )

        if not isinstance(config.get("tie_embeddings", True), bool):
            raise ValueError("tie_embeddings must be a boolean.")

        if not isinstance(config.get("use_bias", True), bool):
            raise ValueError("use_bias must be a boolean.")

        activation = config.get("activation", "silu")

        if not isinstance(activation, str) or activation.lower() not in {
            "relu", "gelu", "silu"
        }:
            raise ValueError(
                "activation must be relu, gelu, or silu."
            )

        normalization = config.get("normalization", "rmsnorm")

        if (
            not isinstance(normalization, str)
            or normalization.lower() not in {"layernorm", "rmsnorm"}
        ):
            raise ValueError(
                "normalization must be layernorm or rmsnorm."
            )

    def build_model(self, config):
        self.validate_config(config)

        d_model = config["d_model"]

        return AgronRetNet(
            vocab_size=config["vocab_size"],
            context_length=config.get("context_length", 512),
            d_model=d_model,
            n_layers=config.get("n_layers", 4),
            n_heads=config.get("n_heads", 6),
            d_ff=config.get("d_ff", d_model * 4),
            dropout=config.get("dropout", 0.1),
            layer_norm_eps=config.get("layer_norm_eps", 1e-5),
            tie_embeddings=config.get("tie_embeddings", True),
            activation=config.get("activation", "silu"),
            normalization=config.get("normalization", "rmsnorm"),
            use_bias=config.get("use_bias", True),
        )
