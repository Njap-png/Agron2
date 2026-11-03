
import json
from pathlib import Path
from typing import Any


class AgronConfig:
    """Loads and validates Agron 2.0 configuration."""

    def __init__(self, config_path: str = "configs/model_config.json"):
        self.config_path = Path(config_path)

        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {self.config_path}"
            )

        with self.config_path.open("r", encoding="utf-8") as file:
            self.settings: dict[str, Any] = json.load(file)

        self.validate()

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

        for key in required:
            if key not in self.settings:
                raise ValueError(f"Missing configuration setting: {key}")

        if self.settings["d_model"] % self.settings["n_heads"] != 0:
            raise ValueError(
                "d_model must be divisible by n_heads."
            )

        for key in ["vocab_size", "context_length", "d_model",
                    "n_layers", "n_heads", "d_ff"]:
            if self.settings[key] <= 0:
                raise ValueError(f"{key} must be greater than zero.")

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
