import json
import math
from pathlib import Path
from typing import Any

from core.monitoring import get_logger


logger = get_logger("agron.core.config")


class AgronConfig:
    """Loads and validates Agron 2.0 configuration."""

    def __init__(self, config_path: str = "configs/model_config.json"):
        self.config_path = Path(config_path)

        logger.debug(
            "Loading Agron configuration from %s",
            self.config_path,
        )

        if not self.config_path.exists():
            logger.error(
                "Configuration file not found: %s",
                self.config_path,
            )
            raise FileNotFoundError(
                f"Configuration file not found: {self.config_path}"
            )

        try:
            with self.config_path.open("r", encoding="utf-8") as file:
                self.settings: dict[str, Any] = json.load(file)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            logger.exception(
                "Failed to read configuration file: %s",
                self.config_path,
            )
            raise

        try:
            self.validate()
        except Exception:
            logger.exception(
                "Configuration validation failed: %s",
                self.config_path,
            )
            raise

        logger.info(
            "Agron configuration loaded successfully: %s",
            self.config_path,
        )

    def validate(self):
        required = [
            "model_name",
            "architecture",
            "vocab_size",
            "context_length",
            "d_model",
            "n_layers",
            "n_heads",
            "d_ff",
        ]

        if not isinstance(self.settings, dict):
            raise ValueError("Configuration root must be a JSON object.")

        for key in required:
            if key not in self.settings:
                raise ValueError(f"Missing configuration setting: {key}")

        for key in ("model_name", "architecture"):
            value = self.settings[key]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a non-empty string.")

        integer_dimensions = (
            "vocab_size",
            "context_length",
            "d_model",
            "n_layers",
            "n_heads",
            "d_ff",
        )
        for key in integer_dimensions:
            value = self.settings[key]
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{key} must be an integer.")
            if value <= 0:
                raise ValueError(f"{key} must be greater than zero.")

        if self.settings["d_model"] % self.settings["n_heads"] != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        for key in ("dropout", "layer_norm_eps", "initializer_range"):
            if key not in self.settings:
                continue
            value = self.settings[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{key} must be a finite number.")
            if key == "dropout":
                if not 0.0 <= value < 1.0:
                    raise ValueError("dropout must be in the range [0, 1).")
            elif value <= 0:
                raise ValueError(f"{key} must be greater than zero.")

        for key in (
            "tie_embeddings",
            "use_bias",
            "use_flash_attention",
            "activation_checkpointing",
        ):
            if key in self.settings and not isinstance(self.settings[key], bool):
                raise ValueError(f"{key} must be a boolean.")

        if "training" in self.settings and not isinstance(
            self.settings["training"], dict
        ):
            raise ValueError("training must be a JSON object.")

    def get(self, key: str, default=None):
        """Get a configuration value."""
        return self.settings.get(key, default)

    def __getattr__(self, name: str):
        """Allow access like config.d_model."""
        settings = self.__dict__.get("settings", {})
        if name in settings:
            return settings[name]
        raise AttributeError(
            f"Configuration has no setting named '{name}'."
        )

    def display(self):
        """Print the model configuration."""
        print("=" * 45)
        print("       AGRON 2.0 CONFIGURATION")
        print("=" * 45)

        for key, value in self.settings.items():
            if key != "training":
                print(f"{key}: {value}")

        print("=" * 45)


if __name__ == "__main__":
    config = AgronConfig()
    config.display()
