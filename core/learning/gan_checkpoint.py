import os
from pathlib import Path

import torch

from core.learning.gan_training import GANTrainingRunner


class GANCheckpointManager:
    """Saves and restores GAN training progress."""

    FORMAT_VERSION = 1

    @classmethod
    def _model_config(cls, model):
        return {
            "noise_dim": model.noise_dim,
            "data_dim": model.data_dim,
            "hidden_dim": model.hidden_dim,
        }

    @classmethod
    def save(cls, runner, path):
        if not isinstance(runner, GANTrainingRunner):
            raise TypeError("runner must be a GANTrainingRunner")

        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        trainer = runner.trainer

        checkpoint = {
            "format_version": cls.FORMAT_VERSION,
            "model_config": cls._model_config(trainer.model),
            "model_state": trainer.model.state_dict(),
            "generator_optimizer_state": (
                trainer.generator_optimizer.state_dict()
            ),
            "discriminator_optimizer_state": (
                trainer.discriminator_optimizer.state_dict()
            ),
            "trainer_steps": trainer.steps,
            "history": runner.history,
        }

        temporary_path = checkpoint_path.with_name(
            checkpoint_path.name + ".tmp"
        )

        try:
            torch.save(checkpoint, temporary_path)
            os.replace(temporary_path, checkpoint_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

        return checkpoint_path

    @classmethod
    def load(
        cls,
        runner,
        path,
        map_location=None,
    ):
        if not isinstance(runner, GANTrainingRunner):
            raise TypeError("runner must be a GANTrainingRunner")

        checkpoint_path = Path(path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=map_location,
            weights_only=True,
        )

        if not isinstance(checkpoint, dict):
            raise ValueError("Checkpoint must contain a dictionary")

        if checkpoint.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("Unsupported checkpoint format version")

        required_keys = {
            "model_config",
            "model_state",
            "generator_optimizer_state",
            "discriminator_optimizer_state",
            "trainer_steps",
            "history",
        }

        if not required_keys.issubset(checkpoint):
            raise ValueError("Checkpoint is missing required fields")

        trainer = runner.trainer
        saved_config = checkpoint["model_config"]
        current_config = cls._model_config(trainer.model)

        if saved_config != current_config:
            raise ValueError(
                "Checkpoint architecture does not match the current GAN model"
            )

        steps = checkpoint["trainer_steps"]
        history = checkpoint["history"]

        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError("Checkpoint trainer_steps is invalid")

        if not isinstance(history, list):
            raise ValueError("Checkpoint history must be a list")

        for entry in history:
            if not isinstance(entry, dict):
                raise ValueError("Checkpoint history contains an invalid entry")

            if not all(
                isinstance(key, str)
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
                for key, value in entry.items()
            ):
                raise ValueError("Checkpoint history contains invalid metrics")

        trainer.model.load_state_dict(checkpoint["model_state"])
        trainer.generator_optimizer.load_state_dict(
            checkpoint["generator_optimizer_state"]
        )
        trainer.discriminator_optimizer.load_state_dict(
            checkpoint["discriminator_optimizer_state"]
        )

        trainer.steps = steps
        runner.history = [
            {key: float(value) for key, value in entry.items()}
            for entry in history
        ]

        return checkpoint_path

    @classmethod
    def find_latest(cls, directory):
        """Find the newest structurally valid GAN checkpoint in a directory."""
        checkpoint_dir = Path(directory)

        if not checkpoint_dir.exists():
            return None

        if not checkpoint_dir.is_dir():
            raise NotADirectoryError(
                f"Checkpoint location is not a directory: {checkpoint_dir}"
            )

        candidates = sorted(
            checkpoint_dir.glob("*.pt"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )

        required_keys = {
            "model_config",
            "model_state",
            "generator_optimizer_state",
            "discriminator_optimizer_state",
            "trainer_steps",
            "history",
        }

        for candidate in candidates:
            try:
                checkpoint = torch.load(
                    candidate,
                    map_location="cpu",
                    weights_only=True,
                )

                if not isinstance(checkpoint, dict):
                    continue

                if checkpoint.get("format_version") != cls.FORMAT_VERSION:
                    continue

                if not required_keys.issubset(checkpoint):
                    continue

                config = checkpoint["model_config"]
                if not isinstance(config, dict):
                    continue

                if set(config) != {"noise_dim", "data_dim", "hidden_dim"}:
                    continue

                if not all(
                    isinstance(config[key], int)
                    and not isinstance(config[key], bool)
                    and config[key] > 0
                    for key in ("noise_dim", "data_dim", "hidden_dim")
                ):
                    continue

                if not isinstance(checkpoint["model_state"], dict):
                    continue

                if not isinstance(
                    checkpoint["generator_optimizer_state"], dict
                ):
                    continue

                if not isinstance(
                    checkpoint["discriminator_optimizer_state"], dict
                ):
                    continue

                steps = checkpoint["trainer_steps"]
                history = checkpoint["history"]

                if (
                    isinstance(steps, bool)
                    or not isinstance(steps, int)
                    or steps < 0
                ):
                    continue

                if not isinstance(history, list):
                    continue

                valid_history = all(
                    isinstance(entry, dict)
                    and all(
                        isinstance(key, str)
                        and isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        for key, value in entry.items()
                    )
                    for entry in history
                )

                if not valid_history:
                    continue

                return candidate

            except (OSError, RuntimeError, ValueError, TypeError, EOFError):
                continue

        return None
