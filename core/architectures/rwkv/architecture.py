import math

from core.interfaces import ArchitectureInterface
from core.architectures.rwkv.model import AgronRWKV


class RWKVArchitecture(ArchitectureInterface):
    """Registry adapter for the Agron RWKV architecture."""

    architecture_name = "rwkv"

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

        integer_options = {
            "context_length": 512,
            "n_layers": 4,
            "expansion_factor": 4,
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

        numeric_options = {
            "dropout": (0.0, 1.0, False),
            "initial_decay": (0.0, 1.0, False),
            "norm_eps": (0.0, 1.0, False),
        }

        for key, (minimum, maximum, _) in numeric_options.items():
            value = config.get(
                key,
                {
                    "dropout": 0.0,
                    "initial_decay": 0.9,
                    "norm_eps": 1e-6,
                }[key],
            )

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not (
                    minimum <= value < maximum
                    if key == "dropout"
                    else minimum < value < maximum
                )
            ):
                raise ValueError(
                    f"{key} must be a finite number in "
                    f"({minimum}, {maximum})."
                )

        dropout = config.get("dropout", 0.0)

        if dropout < 0.0:
            raise ValueError("dropout cannot be negative.")

        if not isinstance(config.get("tie_embeddings", True), bool):
            raise ValueError("tie_embeddings must be a boolean.")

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

        return AgronRWKV(
            vocab_size=config["vocab_size"],
            context_length=config.get("context_length", 512),
            d_model=config["d_model"],
            n_layers=config.get("n_layers", 4),
            expansion_factor=config.get("expansion_factor", 4),
            dropout=config.get("dropout", 0.0),
            initial_decay=config.get("initial_decay", 0.9),
            norm_eps=config.get("norm_eps", 1e-6),
            tie_embeddings=config.get("tie_embeddings", True),
            padding_idx=config.get("padding_idx"),
        )
