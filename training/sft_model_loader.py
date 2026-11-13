import json
from pathlib import Path

import torch
from safetensors.torch import load_model

from core.architectures.transformer import TransformerArchitecture
from training.fingerprints import sha256_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "model_config.json"
DEFAULT_CHECKPOINT_DIR = (
    PROJECT_ROOT / "checkpoints" / "agron2" / "initialization"
)


def load_sft_model(
    config_path=DEFAULT_CONFIG_PATH,
    checkpoint_dir=DEFAULT_CHECKPOINT_DIR,
    device=None,
):
    """Load and verify the original Agron2 initialization checkpoint."""

    config_path = Path(config_path).resolve()
    checkpoint_dir = Path(checkpoint_dir).resolve()

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Model configuration not found: {config_path}"
        )

    metadata_path = checkpoint_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint metadata not found: {metadata_path}"
        )

    with config_path.open("r", encoding="utf-8-sig") as file:
        config = json.load(file)

    with metadata_path.open("r", encoding="utf-8-sig") as file:
        metadata = json.load(file)

    if not isinstance(config, dict):
        raise ValueError("Model configuration must be a JSON object.")

    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint metadata must be a JSON object.")

    if metadata.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint metadata version.")

    if config.get("architecture") != "decoder_transformer":
        raise ValueError("Unsupported model architecture.")

    if metadata.get("architecture") != "decoder_transformer":
        raise ValueError("Unsupported checkpoint architecture.")

    if metadata.get("model_config") != config:
        raise ValueError(
            "Checkpoint configuration does not match the current "
            "model configuration."
        )

    weights_info = metadata.get("weights")
    if not isinstance(weights_info, dict):
        raise ValueError("Checkpoint metadata has no valid weights entry.")

    weights_filename = weights_info.get("file")
    if (
        not isinstance(weights_filename, str)
        or not weights_filename
        or weights_filename in (".", "..")
        or "/" in weights_filename
        or "\\" in weights_filename
        or Path(weights_filename).name != weights_filename
    ):
        raise ValueError("Checkpoint weight filename is invalid.")

    if weights_info.get("format") != "safetensors":
        raise ValueError("Only SafeTensors checkpoints are supported.")

    weights_path = checkpoint_dir / weights_filename
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint weights not found: {weights_path}"
        )

    expected_hash = weights_info.get("sha256")
    if (
        not isinstance(expected_hash, str)
        or len(expected_hash) != 64
        or sha256_file(weights_path) != expected_hash
    ):
        raise ValueError("Checkpoint SHA-256 verification failed.")

    expected_size = weights_info.get("size_bytes")
    if (
        isinstance(expected_size, bool)
        or not isinstance(expected_size, int)
        or expected_size <= 0
        or weights_path.stat().st_size != expected_size
    ):
        raise ValueError("Checkpoint file size verification failed.")

    expected_parameters = metadata.get("parameter_count")
    if (
        isinstance(expected_parameters, bool)
        or not isinstance(expected_parameters, int)
        or expected_parameters <= 0
    ):
        raise ValueError("Checkpoint parameter count is invalid.")

    tie_embeddings = config.get("tie_embeddings")
    if not isinstance(tie_embeddings, bool):
        raise ValueError("tie_embeddings must be a boolean.")

    model = TransformerArchitecture().build_model(config)

    if model.count_parameters() != expected_parameters:
        raise ValueError(
            "Checkpoint parameter count does not match the model."
        )

    missing, unexpected = load_model(
        model,
        str(weights_path),
        strict=True,
        device="cpu",
    )

    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint keys do not match: missing={missing}, "
            f"unexpected={unexpected}"
        )

    if tie_embeddings:
        if (
            model.output_projection.weight
            is not model.embeddings.token_embeddings.weight
        ):
            raise RuntimeError(
                "Tied embedding parameters are not sharing storage."
            )
    elif (
        model.output_projection.weight
        is model.embeddings.token_embeddings.weight
    ):
        raise RuntimeError(
            "Untied embedding parameters unexpectedly share storage."
        )

    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all().item():
            raise ValueError(
                f"Model parameter contains non-finite values: {name}"
            )

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    return model.to(device)
