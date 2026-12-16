"""Reproducible metadata for model evaluation runs."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
from typing import Any

import torch


def _json_fingerprint(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_fingerprint(paths: list[Path]) -> str | None:
    digest = hashlib.sha256()
    found = False
    for path in paths:
        if not path.is_file():
            continue
        found = True
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest() if found else None


def _model_fingerprint(model: Any) -> str | None:
    state_dict = getattr(model, "state_dict", None)
    if not callable(state_dict):
        return None
    digest = hashlib.sha256()
    state = state_dict()
    for name in sorted(state):
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("Model state must contain tensors to fingerprint.")
        value = tensor.detach().to(device="cpu").contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def build_run_metadata(
    generator: Any,
    *,
    generation_config: Any = None,
    source_revision: str | None = None,
) -> dict[str, Any]:
    """Build provenance metadata without requiring a specific generator class."""
    model = getattr(generator, "model", None)
    tokenizer = getattr(generator, "tokenizer", None)

    model_config = getattr(model, "model_config", None)
    if callable(model_config):
        model_config = model_config()
    if model_config is not None and not isinstance(model_config, dict):
        to_dict = getattr(model_config, "to_dict", None)
        model_config = to_dict() if callable(to_dict) else None

    tokenizer_metadata = getattr(tokenizer, "metadata", None)
    tokenizer_paths = [
        Path(path)
        for path in (
            getattr(tokenizer, "tokenizer_path", None),
            getattr(tokenizer, "metadata_path", None),
        )
        if isinstance(path, (str, os.PathLike))
    ]
    tokenizer_fingerprint = _file_fingerprint(tokenizer_paths)
    if tokenizer_fingerprint is None and isinstance(tokenizer_metadata, dict):
        tokenizer_fingerprint = _json_fingerprint(tokenizer_metadata)

    if generation_config is None:
        generation_config_data = None
    elif is_dataclass(generation_config):
        generation_config_data = asdict(generation_config)
    elif isinstance(generation_config, dict):
        generation_config_data = dict(generation_config)
    else:
        generation_config_data = {
            key: value
            for key, value in vars(generation_config).items()
            if not key.startswith("_")
        }

    return {
        "schema_version": 1,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "source_revision": source_revision or os.environ.get("GITHUB_SHA", "unknown"),
        "model_fingerprint": _model_fingerprint(model),
        "model_config": model_config,
        "model_config_fingerprint": (
            _json_fingerprint(model_config) if isinstance(model_config, dict) else None
        ),
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "tokenizer_metadata": tokenizer_metadata if isinstance(tokenizer_metadata, dict) else None,
        "generation_config": generation_config_data,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "device": str(getattr(generator, "device", "unknown")),
        },
    }


__all__ = ["build_run_metadata"]
