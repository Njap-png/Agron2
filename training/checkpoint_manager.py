"""Safe, resumable checkpoints for Agron supervised fine-tuning."""

import copy
import os
import pickle
import random
from pathlib import Path

import numpy as np
import torch

from training.fingerprints import sha256_json


class SFTCheckpointManager:
    """Save, discover, validate, and restore SFT training checkpoints."""

    FORMAT_VERSION = 1

    REQUIRED_KEYS = {
        "format_version",
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "sampler_state",
        "progress",
        "identity",
        "identity_fingerprint",
        "random_states",
    }

    @classmethod
    def identity_fingerprint(cls, identity):
        """Create a stable fingerprint for an experiment identity."""

        if not isinstance(identity, dict):
            raise TypeError("Experiment identity must be a dictionary.")

        if not identity:
            raise ValueError("Experiment identity cannot be empty.")

        if not all(isinstance(key, str) for key in identity):
            raise TypeError("Experiment identity keys must be strings.")

        return sha256_json(identity)

    @classmethod
    def capture_random_states(cls):
        """Capture Python, NumPy, PyTorch CPU, and CUDA RNG states."""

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
            "torch_cpu": torch.get_rng_state().clone(),
            "torch_cuda": (
                [state.clone() for state in torch.cuda.get_rng_state_all()]
                if torch.cuda.is_available()
                else []
            ),
        }

    @classmethod
    def _valid_random_states(cls, states):
        """Validate random states without changing global RNG states."""

        if not isinstance(states, dict):
            return False

        required = {"python", "numpy", "torch_cpu", "torch_cuda"}

        if set(states) != required:
            return False

        try:
            random.Random().setstate(states["python"])

            numpy_state = states["numpy"]

            if not isinstance(numpy_state, dict):
                return False

            if set(numpy_state) != {
                "algorithm",
                "keys",
                "position",
                "has_gaussian",
                "cached_gaussian",
            }:
                return False

            keys = numpy_state["keys"]

            if not isinstance(keys, torch.Tensor):
                return False

            if keys.dtype != torch.uint32 or keys.ndim != 1:
                return False

            np.random.RandomState().set_state((
                numpy_state["algorithm"],
                keys.cpu().numpy().astype(np.uint32, copy=False),
                numpy_state["position"],
                numpy_state["has_gaussian"],
                numpy_state["cached_gaussian"],
            ))

            cpu_state = states["torch_cpu"]

            if not isinstance(cpu_state, torch.Tensor):
                return False

            if cpu_state.dtype != torch.uint8 or cpu_state.ndim != 1:
                return False

            temporary_generator = torch.Generator()
            temporary_generator.set_state(cpu_state.cpu())

            cuda_states = states["torch_cuda"]

            if not isinstance(cuda_states, list):
                return False

            if not all(
                isinstance(state, torch.Tensor)
                and state.dtype == torch.uint8
                and state.ndim == 1
                for state in cuda_states
            ):
                return False

            return True

        except (KeyError, TypeError, ValueError, RuntimeError):
            return False

    @classmethod
    def restore_random_states(cls, states):
        """Restore previously captured random states."""

        if not cls._valid_random_states(states):
            raise ValueError("Checkpoint random states are invalid.")

        numpy_state = states["numpy"]

        if states["torch_cuda"] and torch.cuda.is_available():
            if len(states["torch_cuda"]) != torch.cuda.device_count():
                raise ValueError(
                    "CUDA random states do not match available devices."
                )

        random.setstate(states["python"])

        np.random.set_state((
            numpy_state["algorithm"],
            numpy_state["keys"].cpu().numpy().astype(
                np.uint32,
                copy=False,
            ),
            numpy_state["position"],
            numpy_state["has_gaussian"],
            numpy_state["cached_gaussian"],
        ))

        torch.set_rng_state(states["torch_cpu"].cpu())

        if states["torch_cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(
                [state.cpu() for state in states["torch_cuda"]]
            )

    @classmethod
    def _validate_progress(cls, progress):
        if not isinstance(progress, dict):
            raise TypeError("Training progress must be a dictionary.")

        if not progress:
            raise ValueError("Training progress cannot be empty.")

        if not all(isinstance(key, str) for key in progress):
            raise TypeError("Progress keys must be strings.")

        if progress.get("gradient_accumulation_pending", False):
            raise ValueError(
                "Cannot save a checkpoint with pending gradient accumulation."
            )

        try:
            sha256_json(progress)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Training progress must contain JSON-compatible values."
            ) from error

    @classmethod
    def _validate_checkpoint(cls, checkpoint, expected_identity=None):
        """Validate checkpoint structure and experiment identity."""

        if not isinstance(checkpoint, dict):
            raise ValueError("Checkpoint must contain a dictionary.")

        if set(checkpoint) != cls.REQUIRED_KEYS:
            raise ValueError("Checkpoint has missing or unexpected fields.")

        if checkpoint["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("Unsupported SFT checkpoint format.")

        identity = checkpoint["identity"]

        fingerprint = cls.identity_fingerprint(identity)

        if checkpoint["identity_fingerprint"] != fingerprint:
            raise ValueError("Checkpoint identity fingerprint is invalid.")

        if expected_identity is not None:
            expected_fingerprint = cls.identity_fingerprint(
                expected_identity
            )

            if fingerprint != expected_fingerprint:
                raise ValueError(
                    "Checkpoint belongs to a different experiment."
                )

        cls._validate_progress(checkpoint["progress"])

        if not isinstance(checkpoint["model_state"], dict):
            raise ValueError("Checkpoint model state is invalid.")

        if not isinstance(checkpoint["optimizer_state"], dict):
            raise ValueError("Checkpoint optimizer state is invalid.")

        scheduler_state = checkpoint["scheduler_state"]

        if scheduler_state is not None and not isinstance(
            scheduler_state, dict
        ):
            raise ValueError("Checkpoint scheduler state is invalid.")

        if not isinstance(checkpoint["sampler_state"], dict):
            raise ValueError("Checkpoint sampler state is invalid.")

        if not cls._valid_random_states(checkpoint["random_states"]):
            raise ValueError("Checkpoint random states are invalid.")

    @classmethod
    def _safe_torch_load(cls, path):
        """Load a checkpoint safely and normalize file-corruption errors."""

        try:
            return torch.load(
                Path(path),
                map_location="cpu",
                weights_only=True,
            )
        except (
            pickle.UnpicklingError,
            RuntimeError,
            EOFError,
            OSError,
            ValueError,
            IndexError,
            KeyError,
        ) as error:
            raise ValueError(
                f"Checkpoint file is unreadable or corrupted: {path}"
            ) from error

    @classmethod
    def _read_checkpoint(cls, path):
        checkpoint = cls._safe_torch_load(path)

        cls._validate_checkpoint(checkpoint)

        return checkpoint

    @classmethod
    def save(
        cls,
        path,
        model,
        optimizer,
        scheduler,
        sampler,
        progress,
        identity,
    ):
        """Atomically save a complete SFT training checkpoint."""

        if not isinstance(identity, dict):
            raise TypeError("Experiment identity must be a dictionary.")

        identity_hash = cls.identity_fingerprint(identity)
        cls._validate_progress(progress)

        checkpoint_path = Path(path)

        if checkpoint_path.exists() and checkpoint_path.is_dir():
            raise IsADirectoryError(
                f"Checkpoint path is a directory: {checkpoint_path}"
            )

        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "format_version": cls.FORMAT_VERSION,
            "model_state": copy.deepcopy(model.state_dict()),
            "optimizer_state": copy.deepcopy(optimizer.state_dict()),
            "scheduler_state": (
                copy.deepcopy(scheduler.state_dict())
                if scheduler is not None
                else None
            ),
            "sampler_state": copy.deepcopy(sampler.state_dict()),
            "progress": copy.deepcopy(progress),
            "identity": copy.deepcopy(identity),
            "identity_fingerprint": identity_hash,
            "random_states": cls.capture_random_states(),
        }

        cls._validate_checkpoint(checkpoint, identity)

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
    def _validate_model_compatibility(cls, model, saved_state):
        current_state = model.state_dict()

        if set(current_state) != set(saved_state):
            raise ValueError(
                "Checkpoint model parameters do not match the current model."
            )

        for name, current_value in current_state.items():
            saved_value = saved_state[name]

            if not isinstance(saved_value, torch.Tensor):
                raise ValueError(
                    f"Checkpoint model parameter is invalid: {name}"
                )

            if current_value.shape != saved_value.shape:
                raise ValueError(
                    f"Checkpoint model parameter shape differs: {name}"
                )

    @classmethod
    def load(
        cls,
        path,
        model,
        optimizer,
        scheduler,
        sampler,
        expected_identity,
        progress_validator=None,
    ):
        """Restore training state, rolling back if restoration fails."""

        checkpoint_path = Path(path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        checkpoint = cls._safe_torch_load(checkpoint_path)

        cls._validate_checkpoint(checkpoint, expected_identity)

        if progress_validator is not None:
            progress_validator(
                checkpoint["progress"],
                checkpoint["sampler_state"],
            )

        cls._validate_model_compatibility(
            model,
            checkpoint["model_state"],
        )

        if (scheduler is None) != (
            checkpoint["scheduler_state"] is None
        ):
            raise ValueError(
                "Current scheduler configuration does not match checkpoint."
            )

        # Snapshot every live component before attempting restoration.
        old_model = copy.deepcopy(model.state_dict())
        old_optimizer = copy.deepcopy(optimizer.state_dict())
        old_scheduler = (
            copy.deepcopy(scheduler.state_dict())
            if scheduler is not None
            else None
        )
        old_sampler = copy.deepcopy(sampler.state_dict())
        old_random_states = cls.capture_random_states()

        try:
            model.load_state_dict(
                checkpoint["model_state"],
                strict=True,
            )

            optimizer.load_state_dict(
                checkpoint["optimizer_state"]
            )

            if scheduler is not None:
                scheduler.load_state_dict(
                    checkpoint["scheduler_state"]
                )

            sampler.load_state_dict(
                checkpoint["sampler_state"]
            )

            cls.restore_random_states(checkpoint["random_states"])

        except Exception as error:
            # Restore every component, including components that may already
            # have been changed before the failure occurred.
            try:
                model.load_state_dict(old_model, strict=True)
                optimizer.load_state_dict(old_optimizer)

                if scheduler is not None:
                    scheduler.load_state_dict(old_scheduler)

                sampler.load_state_dict(old_sampler)
                cls.restore_random_states(old_random_states)

            except Exception as rollback_error:
                raise RuntimeError(
                    "Checkpoint restoration failed and rollback was "
                    "also unsuccessful."
                ) from rollback_error

            raise error

        return copy.deepcopy(checkpoint["progress"])

    @classmethod
    def find_latest(cls, directory, expected_identity):
        """Find the newest valid checkpoint for the expected experiment."""

        checkpoint_dir = Path(directory)

        if not checkpoint_dir.exists():
            return None

        if not checkpoint_dir.is_dir():
            raise NotADirectoryError(
                f"Checkpoint location is not a directory: {checkpoint_dir}"
            )

        expected_fingerprint = cls.identity_fingerprint(expected_identity)
        valid_candidates = []

        for candidate in checkpoint_dir.glob("*.pt"):
            try:
                checkpoint = cls._read_checkpoint(candidate)

                if (
                    checkpoint["identity_fingerprint"]
                    != expected_fingerprint
                ):
                    continue

                step = checkpoint["progress"].get("optimizer_step")

                if (
                    isinstance(step, bool)
                    or not isinstance(step, int)
                    or step < 0
                ):
                    continue

                valid_candidates.append((step, candidate))

            except (
                OSError,
                RuntimeError,
                ValueError,
                TypeError,
                EOFError,
            ):
                continue

        if not valid_candidates:
            return None

        valid_candidates.sort(
            key=lambda item: (item[0], item[1].stat().st_mtime),
            reverse=True,
        )

        return valid_candidates[0][1]

    @classmethod
    def load_latest(
        cls,
        directory,
        model,
        optimizer,
        scheduler,
        sampler,
        expected_identity,
        progress_validator=None,
    ):
        """Find and restore the newest valid experiment checkpoint."""

        latest_path = cls.find_latest(
            directory,
            expected_identity,
        )

        if latest_path is None:
            return None

        return cls.load(
            path=latest_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            sampler=sampler,
            expected_identity=expected_identity,
            progress_validator=progress_validator,
        )
