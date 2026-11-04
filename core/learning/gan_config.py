import json
import math
from pathlib import Path
from datetime import datetime, timezone

import torch

from core.learning.gan import GenerativeAdversarialNetwork
from core.learning.gan_trainer import GANTrainer
from core.reproducibility import ReproducibilityManager


class GANExperimentConfig:
    """Capture and persist the configuration of a GAN experiment."""

    FORMAT_VERSION = 1

    @staticmethod
    def _optimizer_config(optimizer):
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a PyTorch optimizer")

        settings = []

        for group in optimizer.param_groups:
            group_settings = {}

            for key, value in group.items():
                if key == "params":
                    continue

                if isinstance(value, bool) or value is None or isinstance(
                    value, (str, int, float)
                ):
                    if isinstance(value, float) and not math.isfinite(value):
                        raise ValueError(
                            f"Optimizer setting {key} must be finite"
                        )
                    group_settings[key] = value
                elif isinstance(value, (tuple, list)):
                    group_settings[key] = list(value)
                elif isinstance(value, dict):
                    group_settings[key] = {
                        str(k): v
                        for k, v in value.items()
                        if isinstance(
                            v, (str, int, float, bool, type(None))
                        )
                    }

            settings.append(group_settings)

        return {
            "type": type(optimizer).__name__,
            "parameter_groups": settings,
        }

    @classmethod
    def capture(
        cls,
        trainer,
        name,
        description="",
        batch_size=None,
        epochs=None,
        seed=None,
        deterministic=None,
    ):
        if not isinstance(trainer, GANTrainer):
            raise TypeError("trainer must be a GANTrainer")

        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string")

        if not isinstance(description, str):
            raise TypeError("description must be a string")

        for field, value in (
            ("batch_size", batch_size),
            ("epochs", epochs),
        ):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(f"{field} must be a positive integer")

        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError("seed must be an integer or None")
            if seed < 0:
                raise ValueError("seed must be non-negative")

        if deterministic is not None and not isinstance(
            deterministic, bool
        ):
            raise TypeError("deterministic must be a boolean or None")

        runtime = ReproducibilityManager.runtime_info()

        if deterministic is None:
            deterministic = runtime["deterministic_algorithms"]

        model = trainer.model

        return {
            "format_version": cls.FORMAT_VERSION,
            "experiment": {
                "name": name.strip(),
                "description": description,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
            "model": {
                "architecture": type(model).__name__,
                "noise_dim": model.noise_dim,
                "data_dim": model.data_dim,
                "hidden_dim": model.hidden_dim,
            },
            "training": {
                "batch_size": batch_size,
                "epochs": epochs,
            },
            "optimizers": {
                "generator": cls._optimizer_config(
                    trainer.generator_optimizer
                ),
                "discriminator": cls._optimizer_config(
                    trainer.discriminator_optimizer
                ),
            },
            "reproducibility": {
                "seed": seed,
                "deterministic": deterministic,
                "runtime": runtime,
            },
        }

    @classmethod
    def save(cls, config, path):
        if not isinstance(config, dict):
            raise TypeError("config must be a dictionary")

        if not isinstance(path, (str, Path)):
            raise TypeError("path must be a filesystem path")

        destination = Path(path)

        if destination.suffix.lower() != ".json":
            raise ValueError("configuration file must use .json extension")

        destination.parent.mkdir(parents=True, exist_ok=True)

        temporary = destination.with_name(destination.name + ".tmp")

        try:
            with temporary.open("w", encoding="utf-8") as file:
                json.dump(config, file, indent=2, allow_nan=False)
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()

        return destination

    @classmethod
    def load(cls, path):
        if not isinstance(path, (str, Path)):
            raise TypeError("path must be a filesystem path")

        source = Path(path)

        if not source.is_file():
            raise FileNotFoundError(f"Configuration not found: {source}")

        with source.open("r", encoding="utf-8") as file:
            config = json.load(file)

        if not isinstance(config, dict):
            raise ValueError("Configuration must contain a JSON object")

        if config.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("Unsupported configuration format version")

        required = {"experiment", "model", "training", "optimizers"}

        if not required.issubset(config):
            raise ValueError("Configuration is missing required sections")

        return config
