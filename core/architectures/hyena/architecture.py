import math

from core.interfaces import ArchitectureInterface
from core.architectures.hyena.model import AgronHyena


class HyenaArchitecture(ArchitectureInterface):
    """Registry adapter for the Agron Hyena-inspired architecture."""

    architecture_name = "hyena"

    def validate_config(self, config):
        if not isinstance(config, dict):
            raise ValueError("config must be a dictionary.")

        for key in ("vocab_size", "d_model"):
            value = config.get(key)

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(
                    f"{key} must be a positive integer."
                )

        if "context_length" in config:
            context_length = config["context_length"]

            if (
                isinstance(context_length, bool)
                or not isinstance(context_length, int)
                or context_length <= 0
            ):
                raise ValueError(
                    "context_length must be a positive integer."
                )

        integer_options = {
            "max_length": config.get(
                "context_length", 512
            ),
            "n_layers": 4,
            "d_ff": config["d_model"] * 4,
            "filter_hidden_dimension": 64,
            "filter_layers": 3,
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

        filter_layers = config.get("filter_layers", 3)

        if filter_layers < 2:
            raise ValueError(
                "filter_layers must be at least 2."
            )

        dropout = config.get("dropout", 0.0)

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not math.isfinite(dropout)
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError(
                "dropout must be a finite number in [0, 1)."
            )

        norm_eps = config.get("norm_eps", 1e-6)

        if (
            isinstance(norm_eps, bool)
            or not isinstance(norm_eps, (int, float))
            or not math.isfinite(norm_eps)
            or norm_eps <= 0.0
        ):
            raise ValueError(
                "norm_eps must be a positive finite number."
            )

        padding_idx = config.get("padding_idx")

        if padding_idx is not None:
            if (
                isinstance(padding_idx, bool)
                or not isinstance(padding_idx, int)
                or not 0 <= padding_idx < config["vocab_size"]
            ):
                raise ValueError(
                    "padding_idx must be within the vocabulary."
                )

    def build_model(self, config):
        self.validate_config(config)

        d_model = config["d_model"]

        return AgronHyena(
            vocab_size=config["vocab_size"],
            d_model=d_model,
            max_length=config.get(
                "max_length",
                config.get("context_length", 512),
            ),
            n_layers=config.get("n_layers", 4),
            d_ff=config.get("d_ff", d_model * 4),
            filter_hidden_dimension=config.get(
                "filter_hidden_dimension", 64
            ),
            filter_layers=config.get("filter_layers", 3),
            dropout=config.get("dropout", 0.0),
            norm_eps=config.get("norm_eps", 1e-6),
            padding_idx=config.get("padding_idx"),
        )
