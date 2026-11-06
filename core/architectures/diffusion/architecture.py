import math

from core.interfaces import ArchitectureInterface
from core.architectures.diffusion.model import DiffusionModel


class DiffusionArchitecture(ArchitectureInterface):
    """Registry adapter for the one-dimensional DDPM architecture."""

    architecture_name = "diffusion"

    def validate_config(self, config):
        if not isinstance(config, dict):
            raise ValueError("config must be a dictionary.")

        integer_options = {
            "input_channels": 1,
            "hidden_channels": 64,
            "time_embedding_dim": 128,
            "num_residual_blocks": 4,
            "num_timesteps": 1000,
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

        if config.get("hidden_channels", 64) < 2:
            raise ValueError("hidden_channels must be at least 2.")

        if config.get("time_embedding_dim", 128) < 2:
            raise ValueError("time_embedding_dim must be at least 2.")

        if config.get("num_timesteps", 1000) < 2:
            raise ValueError("num_timesteps must be at least 2.")

        dropout = config.get("dropout", 0.0)

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not math.isfinite(dropout)
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError("dropout must be a finite number in [0, 1).")

        max_period = config.get("max_period", 10000.0)

        if (
            isinstance(max_period, bool)
            or not isinstance(max_period, (int, float))
            or not math.isfinite(max_period)
            or max_period <= 0
        ):
            raise ValueError("max_period must be a positive finite number.")

        schedule = config.get("schedule", "linear")

        if not isinstance(schedule, str):
            raise ValueError("schedule must be a string.")

        if schedule.strip().lower() not in {"linear", "cosine"}:
            raise ValueError("schedule must be 'linear' or 'cosine'.")

        beta_start = config.get("beta_start", 1e-4)
        beta_end = config.get("beta_end", 2e-2)

        for key, value in (
            ("beta_start", beta_start),
            ("beta_end", beta_end),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0.0 < value < 1.0
            ):
                raise ValueError(f"{key} must be between 0 and 1.")

        if beta_start >= beta_end:
            raise ValueError("beta_start must be smaller than beta_end.")

        cosine_offset = config.get("cosine_offset", 0.008)

        if (
            isinstance(cosine_offset, bool)
            or not isinstance(cosine_offset, (int, float))
            or not math.isfinite(cosine_offset)
            or cosine_offset < 0
        ):
            raise ValueError(
                "cosine_offset must be a finite non-negative number."
            )

    def build_model(self, config):
        self.validate_config(config)

        return DiffusionModel(
            input_channels=config.get("input_channels", 1),
            hidden_channels=config.get("hidden_channels", 64),
            time_embedding_dim=config.get("time_embedding_dim", 128),
            num_residual_blocks=config.get("num_residual_blocks", 4),
            num_timesteps=config.get("num_timesteps", 1000),
            schedule=config.get("schedule", "linear"),
            beta_start=config.get("beta_start", 1e-4),
            beta_end=config.get("beta_end", 2e-2),
            cosine_offset=config.get("cosine_offset", 0.008),
            dropout=config.get("dropout", 0.0),
            max_period=config.get("max_period", 10000.0),
        )
