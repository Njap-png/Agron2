from core.interfaces import ArchitectureInterface
from core.architectures.gnn.model import AgronGNN


class GNNArchitecture(ArchitectureInterface):
    """Registry adapter for the Agron GNN architecture."""

    architecture_name = "gnn"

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
            "num_heads": 4,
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

        layer_type = config.get("layer_type", "attention")

        if layer_type not in ("attention", "convolution"):
            raise ValueError(
                "layer_type must be attention or convolution."
            )

        if (
            layer_type == "attention"
            and config["d_model"] % config.get("num_heads", 4) != 0
        ):
            raise ValueError(
                "d_model must be divisible by num_heads for attention."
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

        return AgronGNN(
            vocab_size=config["vocab_size"],
            d_model=config["d_model"],
            n_layers=config.get("n_layers", 4),
            layer_type=config.get("layer_type", "attention"),
            num_heads=config.get("num_heads", 4),
            dropout=config.get("dropout", 0.1),
            padding_idx=config.get("padding_idx"),
        )
