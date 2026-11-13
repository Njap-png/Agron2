import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_model, save_model

from core.architectures.transformer import TransformerArchitecture


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "model_config.json"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "checkpoints" / "agron2" / "initialization"
)


def _validate_seed(seed: int) -> None:
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not 0 <= seed <= (2**63 - 2)
    ):
        raise ValueError("seed must be an integer between 0 and 2**63 - 2.")


def _load_config(config_path: Path) -> dict:
    if not config_path.is_file():
        raise FileNotFoundError(f"Model configuration not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    if not isinstance(config, dict):
        raise ValueError("Model configuration must be a JSON object.")

    if config.get("architecture") != "decoder_transformer":
        raise ValueError(
            "Fresh initialization currently supports decoder_transformer only."
        )

    return config


def _build_model(config: dict, seed: int):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = TransformerArchitecture().build_model(config)

    return model.cpu()


def _verify_model(model: torch.nn.Module, expected_tied_embeddings: bool) -> int:
    parameters = list(model.parameters())

    if not parameters:
        raise RuntimeError("The model contains no parameters.")

    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all().item():
            raise RuntimeError(
                f"Model parameter '{name}' contains non-finite values."
            )

    embeddings_are_tied = (
        model.output_projection.weight
        is model.embeddings.token_embeddings.weight
    )
    if embeddings_are_tied != expected_tied_embeddings:
        raise RuntimeError(
            "Input/output embedding tying does not match the configuration."
        )

    return sum(
        parameter.numel()
        for parameter in parameters
        if parameter.requires_grad
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def initialize_model(
    config_path: Path = DEFAULT_CONFIG,
    output_dir: Path = DEFAULT_OUTPUT,
    seed: int = 42,
) -> dict:
    """Initialize, save, reload, and verify a completely fresh model."""

    _validate_seed(seed)

    config_path = Path(config_path).resolve()
    output_dir = Path(output_dir).resolve()

    if output_dir.exists():
        raise FileExistsError(
            f"Initialization already exists; refusing to overwrite: {output_dir}"
        )

    config = _load_config(config_path)
    model = _build_model(config, seed)
    tie_embeddings = config.get("tie_embeddings", True)
    if not isinstance(tie_embeddings, bool):
        raise ValueError("tie_embeddings must be a boolean.")

    parameter_count = _verify_model(model, tie_embeddings)

    output_dir.parent.mkdir(parents=True, exist_ok=True)

    temporary_dir = Path(
        tempfile.mkdtemp(
            prefix=".agron2-initialization-",
            dir=output_dir.parent,
        )
    )

    try:
        weights_path = temporary_dir / "model.safetensors"

        save_model(
            model,
            str(weights_path),
            metadata={
                "model_name": str(config.get("model_name", "Agron-2.0")),
                "architecture": str(config["architecture"]),
                "initialization_seed": str(seed),
            },
        )

        if not weights_path.is_file() or weights_path.stat().st_size == 0:
            raise RuntimeError("SafeTensors weight file was not created.")

        # Build a second model using a different seed, then restore the
        # saved weights. This verifies the checkpoint independently.
        verification_model = _build_model(config, seed + 1)

        missing, unexpected = load_model(
            verification_model,
            weights_path,
            strict=True,
            device="cpu",
        )

        if missing or unexpected:
            raise RuntimeError(
                f"Checkpoint key mismatch: missing={missing}, "
                f"unexpected={unexpected}"
            )

        _verify_model(verification_model, tie_embeddings)

        original_parameters = dict(model.named_parameters())
        restored_parameters = dict(verification_model.named_parameters())

        if original_parameters.keys() != restored_parameters.keys():
            raise RuntimeError("Reloaded model parameter names do not match.")

        for name, original in original_parameters.items():
            restored = restored_parameters[name]

            if not torch.equal(original, restored):
                raise RuntimeError(
                    f"Reloaded parameter does not match: {name}"
                )

        _verify_model(verification_model, tie_embeddings)

        metadata = {
            "format_version": 1,
            "model_name": config.get("model_name", "Agron-2.0"),
            "architecture": config["architecture"],
            "initialization": {
                "method": "fresh_random_initialization",
                "seed": seed,
                "initializer_range": config.get("initializer_range", 0.02),
            },
            "model_config": config,
            "parameter_count": parameter_count,
            "weights": {
                "file": "model.safetensors",
                "size_bytes": weights_path.stat().st_size,
                "sha256": _sha256(weights_path),
                "format": "safetensors",
            },
            "verification": {
                "all_parameters_finite": True,
                "tied_embeddings_preserved": tie_embeddings,
                "checkpoint_reload_successful": True,
                "all_parameters_match_after_reload": True,
            },
            "torch_version": torch.__version__,
        }

        metadata_path = temporary_dir / "metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # Publish both artifacts together only after every verification passes.
        os.rename(temporary_dir, output_dir)

        return metadata

    finally:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Initialize and save fresh Agron2 Transformer weights."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    metadata = initialize_model(
        config_path=args.config,
        output_dir=args.output_dir,
        seed=args.seed,
    )

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
