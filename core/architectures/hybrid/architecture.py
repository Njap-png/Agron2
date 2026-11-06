from math import isfinite

from core.interfaces import ArchitectureInterface


class HybridArchitecture(ArchitectureInterface):
    """Registry adapter for collaborative hybrid neural networks."""

    architecture_name = "hybrid"

    SUPPORTED_SPECIALISTS = {
        "transformer",
        "rnn",
        "lstm",
        "gru",
        "mamba",
        "moe",
        "cnn",
        "gnn",
        "rwkv",
        "retnet",
        "hyena",
        "s4",
    }

    SUPPORTED_MODES = {"specialist", "collaborative"}
    SUPPORTED_FUSION_METHODS = {"learned", "attention", "both"}

    def validate_config(self, config):
        if not isinstance(config, dict):
            raise ValueError("config must be a dictionary.")

        for key in ("vocab_size", "d_model", "context_length"):
            value = config.get(key)

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(
                    f"{key} must be a positive integer."
                )

        n_heads = config.get("n_heads", 6)

        if (
            isinstance(n_heads, bool)
            or not isinstance(n_heads, int)
            or n_heads <= 0
        ):
            raise ValueError("n_heads must be a positive integer.")

        if config["d_model"] % n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads."
            )

        dropout = config.get("dropout", 0.1)

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not isfinite(dropout)
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError(
                "dropout must be a finite number in [0, 1)."
            )

        mode = config.get("mode", "collaborative")

        if mode not in self.SUPPORTED_MODES:
            raise ValueError(
                f"mode must be one of {sorted(self.SUPPORTED_MODES)}."
            )

        fusion_method = config.get("fusion_method", "learned")

        if fusion_method not in self.SUPPORTED_FUSION_METHODS:
            raise ValueError(
                "fusion_method must be one of "
                f"{sorted(self.SUPPORTED_FUSION_METHODS)}."
            )

        specialist = config.get("default_specialist", "transformer")

        if specialist not in self.SUPPORTED_SPECIALISTS:
            raise ValueError(
                f"Unknown default specialist: {specialist}."
            )

    def build_model(self, config):
        self.validate_config(config)

        # Lazy import prevents a circular dependency with initialization.
        from core.collaboration.coordinator import (
            NeuralNetworkCoordinator,
        )

        model = NeuralNetworkCoordinator(
            config=config,
            mode=config.get("mode", "collaborative"),
            fusion_method=config.get("fusion_method", "learned"),
        )

        model.default_specialist = config.get(
            "default_specialist",
            "transformer",
        )

        return model
