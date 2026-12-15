"""Versioned, weights-only inference checkpoints for Agron models."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import nn


class InferenceCheckpoint:
    """Save and load model weights with explicit config/tokenizer identity."""

    FORMAT_VERSION = 1
    REQUIRED_KEYS = {
        "format_version",
        "model_state",
        "model_config",
        "tokenizer_metadata",
        "model_config_fingerprint",
        "tokenizer_fingerprint",
    }

    @staticmethod
    def _fingerprint(value: dict[str, Any], label: str) -> str:
        if not isinstance(value, dict) or not value:
            raise ValueError(f"{label} must be a non-empty dictionary.")
        try:
            encoded = json.dumps(
                value,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError) as error:
            raise ValueError(f"{label} must contain JSON-safe values.") from error
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def save(
        cls,
        path: str | Path,
        model: nn.Module,
        model_config: dict[str, Any],
        tokenizer_metadata: dict[str, Any],
    ) -> Path:
        """Atomically save weights and immutable inference identity metadata."""
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module.")

        config_fingerprint = cls._fingerprint(model_config, "model_config")
        tokenizer_fingerprint = cls._fingerprint(
            tokenizer_metadata, "tokenizer_metadata"
        )
        live_config = getattr(model, "model_config", None)
        if live_config is not None and cls._fingerprint(
            live_config, "model.model_config"
        ) != config_fingerprint:
            raise ValueError("Provided model configuration does not match the model.")
        raw_state = model.state_dict()
        if not raw_state or not all(
            isinstance(value, torch.Tensor) for value in raw_state.values()
        ):
            raise ValueError("Model state must contain only tensors.")
        state = {
            key: value.detach().cpu().clone()
            for key, value in raw_state.items()
        }

        payload = {
            "format_version": cls.FORMAT_VERSION,
            "model_state": state,
            "model_config": model_config,
            "tokenizer_metadata": tokenizer_metadata,
            "model_config_fingerprint": config_fingerprint,
            "tokenizer_fingerprint": tokenizer_fingerprint,
        }

        destination = Path(path)
        if destination.exists() and destination.is_dir():
            raise IsADirectoryError(f"Checkpoint path is a directory: {destination}.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
            torch.save(payload, temporary_path)
            os.replace(temporary_path, destination)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
        return destination

    @classmethod
    def _read(cls, path: str | Path) -> dict[str, Any]:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, EOFError, ValueError, TypeError) as error:
            raise ValueError(f"Inference checkpoint is unreadable: {path}") from error
        if not isinstance(payload, dict) or set(payload) != cls.REQUIRED_KEYS:
            raise ValueError("Inference checkpoint has missing or unexpected fields.")
        if (
            isinstance(payload["format_version"], bool)
            or not isinstance(payload["format_version"], int)
            or payload["format_version"] != cls.FORMAT_VERSION
        ):
            raise ValueError("Unsupported inference checkpoint format version.")
        if not isinstance(payload["model_state"], dict) or not payload["model_state"]:
            raise ValueError("Inference checkpoint model state is invalid.")
        if not all(
            isinstance(value, torch.Tensor)
            for value in payload["model_state"].values()
        ):
            raise ValueError("Inference checkpoint state must contain tensors only.")
        if payload["model_config_fingerprint"] != cls._fingerprint(
            payload["model_config"], "model_config"
        ):
            raise ValueError("Inference checkpoint model configuration fingerprint is invalid.")
        if payload["tokenizer_fingerprint"] != cls._fingerprint(
            payload["tokenizer_metadata"], "tokenizer_metadata"
        ):
            raise ValueError("Inference checkpoint tokenizer fingerprint is invalid.")
        return payload

    @classmethod
    def load(
        cls,
        path: str | Path,
        model: nn.Module,
        expected_model_config: dict[str, Any],
        expected_tokenizer_metadata: dict[str, Any],
    ) -> None:
        """Validate artifact identity and tensor compatibility before loading."""
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module.")
        payload = cls._read(path)
        expected_config_fingerprint = cls._fingerprint(
            expected_model_config, "expected_model_config"
        )
        if payload["model_config_fingerprint"] != expected_config_fingerprint:
            raise ValueError("Inference checkpoint model configuration does not match.")
        live_config = getattr(model, "model_config", None)
        if live_config is not None and cls._fingerprint(
            live_config, "model.model_config"
        ) != expected_config_fingerprint:
            raise ValueError("Target model configuration does not match the checkpoint.")
        if payload["tokenizer_fingerprint"] != cls._fingerprint(
            expected_tokenizer_metadata, "expected_tokenizer_metadata"
        ):
            raise ValueError("Inference checkpoint tokenizer does not match.")

        current = model.state_dict()
        saved = payload["model_state"]
        if set(current) != set(saved):
            raise ValueError("Inference checkpoint parameter names do not match the model.")
        for name, current_tensor in current.items():
            if current_tensor.shape != saved[name].shape:
                raise ValueError(f"Inference checkpoint tensor shape differs: {name}.")
        model.load_state_dict(saved, strict=True)
