from core.interfaces import ArchitectureInterface
from core.architectures.moe.model import AgronMoE


class MoEArchitecture(ArchitectureInterface):
    """Architecture adapter for Agron's Mixture of Experts model."""

    architecture_name = "moe"

    def validate_config(self, config):
        if not isinstance(config, dict):
            raise TypeError("MoE configuration must be a dictionary.")

        positive_integer_fields = (
            "vocab_size",
            "d_model",
            "num_experts",
            "top_k",
            "expert_hidden_dim",
        )

        for field in positive_integer_fields:
            value = config.get(field)

            if value is None:
                continue

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(
                    f"{field} must be a positive integer."
                )

        for field in ("vocab_size", "d_model"):
            if field not in config:
                raise ValueError(f"{field} is required.")

        num_experts = config.get("num_experts", 4)
        top_k = config.get("top_k", 2)

        if top_k > num_experts:
            raise ValueError(
                "top_k cannot exceed num_experts."
            )

        dropout = config.get("dropout", 0.1)

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError("dropout must be a number in [0, 1).")

        activation = config.get("activation", "silu")

        if activation not in ("relu", "gelu", "silu"):
            raise ValueError(
                "activation must be relu, gelu, or silu."
            )

        use_bias = config.get("use_bias", True)

        if not isinstance(use_bias, bool):
            raise TypeError("use_bias must be a boolean.")

        padding_idx = config.get("padding_idx")

        if padding_idx is not None:
            if (
                isinstance(padding_idx, bool)
                or not isinstance(padding_idx, int)
                or not 0 <= padding_idx < config["vocab_size"]
            ):
                raise ValueError(
                    "padding_idx must be a valid vocabulary index."
                )

    def build_model(self, config):
        self.validate_config(config)

        return AgronMoE(
            vocab_size=config["vocab_size"],
            d_model=config["d_model"],
            num_experts=config.get("num_experts", 4),
            top_k=config.get("top_k", 2),
            expert_hidden_dim=config.get("expert_hidden_dim"),
            dropout=config.get("dropout", 0.1),
            activation=config.get("activation", "silu"),
            use_bias=config.get("use_bias", True),
            padding_idx=config.get("padding_idx"),
        )
