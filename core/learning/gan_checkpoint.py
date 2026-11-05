import os
import random
from pathlib import Path

import numpy as np
import torch

from core.learning.gan_training import GANTrainingRunner
from core.learning.gan_early_stopping import GANEarlyStopping


class GANCheckpointManager:
    """Saves and restores GAN training progress and random states."""

    FORMAT_VERSION = 1

    @classmethod
    def _model_config(cls, model):
        return {
            "noise_dim": model.noise_dim,
            "data_dim": model.data_dim,
            "hidden_dim": model.hidden_dim,
        }

    @classmethod
    def _capture_random_states(cls):
        numpy_state = np.random.get_state()

        return {
            "python": random.getstate(),
            "numpy": {
                "algorithm": numpy_state[0],
                "keys": torch.from_numpy(numpy_state[1].copy()),
                "position": int(numpy_state[2]),
                "has_gaussian": int(numpy_state[3]),
                "cached_gaussian": float(numpy_state[4]),
            },
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else []
            ),
        }

    @classmethod
    def _restore_random_states(cls, states):
        if states is None:
            return

        if not isinstance(states, dict):
            raise ValueError("Checkpoint random states must be a dictionary")

        required = {"python", "numpy", "torch_cpu", "torch_cuda"}
        if not required.issubset(states):
            raise ValueError("Checkpoint random states are incomplete")

        try:
            random.setstate(states["python"])

            numpy_state = states["numpy"]
            if not isinstance(numpy_state, dict):
                raise ValueError("Invalid NumPy random state")

            keys = numpy_state["keys"]
            if not isinstance(keys, torch.Tensor):
                raise ValueError("Invalid NumPy random-state keys")

            np.random.set_state((
                numpy_state["algorithm"],
                keys.cpu().numpy().astype(np.uint32, copy=False),
                numpy_state["position"],
                numpy_state["has_gaussian"],
                numpy_state["cached_gaussian"],
            ))

            torch_state = states["torch_cpu"]
            if not isinstance(torch_state, torch.Tensor):
                raise ValueError("Invalid PyTorch CPU random state")

            torch.set_rng_state(torch_state.cpu())

            cuda_states = states["torch_cuda"]
            if not isinstance(cuda_states, list):
                raise ValueError("Invalid CUDA random states")

            if cuda_states and torch.cuda.is_available():
                if len(cuda_states) != torch.cuda.device_count():
                    raise ValueError(
                        "CUDA random states do not match available devices"
                    )
                torch.cuda.set_rng_state_all(
                    [state.cpu() for state in cuda_states]
                )

        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(
                "Could not restore checkpoint random states"
            ) from exc

    @classmethod
    def _valid_evaluation_history(cls, history):
        if not isinstance(history, list):
            return False

        if not history:
            return True

        required_fields = {
            "epoch",
            "real_score_mean",
            "fake_score_mean",
            "real_accuracy",
            "fake_accuracy",
            "discriminator_accuracy",
            "feature_mean_l2_distance",
            "feature_std_l2_distance",
            "real_feature_std_mean",
            "fake_feature_std_mean",
            "feature_diversity_ratio",
        }

        for entry in history:
            if not isinstance(entry, dict):
                return False

            if set(entry) != required_fields:
                return False

            for key, value in entry.items():
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not np.isfinite(value)
                ):
                    return False

            epoch = entry["epoch"]
            if epoch <= 0 or not float(epoch).is_integer():
                return False

            for key in (
                "real_score_mean",
                "fake_score_mean",
                "real_accuracy",
                "fake_accuracy",
                "discriminator_accuracy",
            ):
                if not 0.0 <= entry[key] <= 1.0:
                    return False

            for key in (
                "feature_mean_l2_distance",
                "feature_std_l2_distance",
                "real_feature_std_mean",
                "fake_feature_std_mean",
                "feature_diversity_ratio",
            ):
                if entry[key] < 0.0:
                    return False

        return True

    @classmethod
    def _valid_early_stopping_state(cls, state):
        if state is None:
            return True

        try:
            stopper = GANEarlyStopping()
            stopper.load_state_dict(state)
            return True
        except (TypeError, ValueError, KeyError):
            return False

    @classmethod
    def save(cls, runner, path):
        if not isinstance(runner, GANTrainingRunner):
            raise TypeError("runner must be a GANTrainingRunner")

        if not cls._valid_evaluation_history(runner.evaluation_history):
            raise ValueError("Runner evaluation_history is invalid")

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
            "evaluation_history": runner.evaluation_history,
            "advanced_evaluation_history": runner.advanced_evaluation_history,
            "early_stopping_state": (
                runner.early_stopping.state_dict()
                if runner.early_stopping is not None
                else None
            ),
            "random_states": cls._capture_random_states(),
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
    def load(cls, runner, path, map_location=None):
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
        evaluation_history = checkpoint.get("evaluation_history", [])
        advanced_evaluation_history = checkpoint.get("advanced_evaluation_history", [])
        early_stopping_state = checkpoint.get("early_stopping_state")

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
                and np.isfinite(value)
                for key, value in entry.items()
            ):
                raise ValueError("Checkpoint history contains invalid metrics")

        if not cls._valid_evaluation_history(evaluation_history):
            raise ValueError("Checkpoint evaluation_history is invalid")
        if not cls._valid_advanced_evaluation_history(advanced_evaluation_history):
            raise ValueError("Checkpoint advanced_evaluation_history is invalid")
        if not cls._valid_early_stopping_state(early_stopping_state):
            raise ValueError("Checkpoint early_stopping_state is invalid")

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
        runner.evaluation_history = [
            {key: float(value) for key, value in entry.items()}
            for entry in evaluation_history
        ]
        runner.advanced_evaluation_history = [
            {key: float(value) for key, value in entry.items()}
            for entry in advanced_evaluation_history
        ]
        if early_stopping_state is not None:
            if runner.early_stopping is None:
                runner.early_stopping = GANEarlyStopping()
            runner.early_stopping.load_state_dict(early_stopping_state)
        else:
            runner.early_stopping = None

        # Restore random states last, after model and optimizer restoration.
        # Older checkpoints without this field remain supported.
        cls._restore_random_states(checkpoint.get("random_states"))

        return checkpoint_path

    @classmethod
    def _valid_random_states(cls, states):
        if states is None:
            return True

        if not isinstance(states, dict):
            return False

        required = {"python", "numpy", "torch_cpu", "torch_cuda"}
        if not required.issubset(states):
            return False

        numpy_state = states["numpy"]
        if not isinstance(numpy_state, dict):
            return False

        if not isinstance(numpy_state.get("algorithm"), str):
            return False

        keys = numpy_state.get("keys")
        if not isinstance(keys, torch.Tensor):
            return False

        if keys.dtype != torch.uint32 or keys.ndim != 1:
            return False

        if not isinstance(numpy_state.get("position"), int):
            return False

        if not isinstance(numpy_state.get("has_gaussian"), int):
            return False

        if not isinstance(numpy_state.get("cached_gaussian"), (int, float)):
            return False

        if not isinstance(states["torch_cpu"], torch.Tensor):
            return False

        if not isinstance(states["torch_cuda"], list):
            return False

        if not all(
            isinstance(state, torch.Tensor)
            for state in states["torch_cuda"]
        ):
            return False

        try:
            random.Random().setstate(states["python"])
        except (TypeError, ValueError):
            return False

        return True

    @classmethod
    def find_latest(cls, directory):
        """Find the newest structurally valid GAN checkpoint."""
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

                if not cls._valid_random_states(
                    checkpoint.get("random_states")
                ):
                    continue

                if not cls._valid_evaluation_history(
                    checkpoint.get("evaluation_history", [])
                ):
                    continue
                if not cls._valid_advanced_evaluation_history(
                    checkpoint.get("advanced_evaluation_history", [])
                ):
                    continue
                if not cls._valid_early_stopping_state(
                    checkpoint.get("early_stopping_state")
                ):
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
                        and np.isfinite(value)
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

    @classmethod
    def load_latest(cls, runner, directory, map_location=None):
        """Find and restore the newest valid checkpoint."""
        latest_path = cls.find_latest(directory)

        if latest_path is None:
            return None

        return cls.load(
            runner,
            latest_path,
            map_location=map_location,
        )

    @classmethod
    def _valid_advanced_evaluation_history(cls, history):
        if not isinstance(history, list):
            return False

        required_fields = {
            "epoch",
            "frechet_feature_distance",
        }

        for entry in history:
            if not isinstance(entry, dict):
                return False

            if set(entry) != required_fields:
                return False

            epoch = entry["epoch"]
            distance = entry["frechet_feature_distance"]

            if (
                isinstance(epoch, bool)
                or not isinstance(epoch, (int, float))
                or not np.isfinite(epoch)
                or epoch <= 0
                or not float(epoch).is_integer()
            ):
                return False

            if (
                isinstance(distance, bool)
                or not isinstance(distance, (int, float))
                or not np.isfinite(distance)
                or distance < 0
            ):
                return False

        return True
