from core.interfaces import ArchitectureInterface
from core.architectures.s4.model import AgronS4


class S4Architecture(ArchitectureInterface):
    """Registry adapter for the Agron S4-inspired architecture."""

    architecture_name = "s4"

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
            "n_layers": 4,
            "state_dimension": 16,
            "expansion_factor": 2,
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

        dropout = config.get("dropout", 0.0)

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError(
                "dropout must be a number in [0, 1)."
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

        return AgronS4(
            vocab_size=config["vocab_size"],
            d_model=config["d_model"],
            n_layers=config.get("n_layers", 4),
            state_dimension=config.get("state_dimension", 16),
            expansion_factor=config.get("expansion_factor", 2),
            dropout=config.get("dropout", 0.0),
            padding_idx=config.get("padding_idx"),
        )
