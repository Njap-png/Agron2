from core.interfaces import ArchitectureInterface
from core.architectures.cnn.model import AgronCNN


class CNNArchitecture(ArchitectureInterface):
    """Registry adapter for the Agron CNN architecture."""

    architecture_name = "cnn"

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
            "kernel_size": 3,
            "dilation_base": 2,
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

        dropout = config.get("dropout", 0.1)

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError(
                "dropout must be a number in [0, 1)."
            )

        activation = config.get("activation", "gelu")

        if activation not in ("relu", "gelu", "silu"):
            raise ValueError(
                "activation must be relu, gelu or silu."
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

        return AgronCNN(
            vocab_size=config["vocab_size"],
            d_model=config["d_model"],
            n_layers=config.get("n_layers", 4),
            kernel_size=config.get("kernel_size", 3),
            dilation_base=config.get("dilation_base", 2),
            dropout=config.get("dropout", 0.1),
            activation=config.get("activation", "gelu"),
            padding_idx=config.get("padding_idx"),
        )
