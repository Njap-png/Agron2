import json

import pytest
import torch

from training.initialize_model import initialize_model
from training.sft_model_loader import load_sft_model


def _create_checkpoint(tmp_path, *, tie_embeddings=True):
    config = {
        "model_name": "Agron2-SFT-Test",
        "architecture": "decoder_transformer",
        "vocab_size": 64,
        "context_length": 32,
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 4,
        "d_ff": 64,
        "dropout": 0.0,
        "initializer_range": 0.02,
        "tie_embeddings": tie_embeddings,
        "activation": "silu",
    }

    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    checkpoint_dir = tmp_path / "checkpoint"

    initialize_model(
        config_path=config_path,
        output_dir=checkpoint_dir,
        seed=42,
    )

    return config_path, checkpoint_dir


def _read_metadata(checkpoint_dir):
    path = checkpoint_dir / "metadata.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _write_metadata(checkpoint_dir, metadata):
    path = checkpoint_dir / "metadata.json"
    path.write_text(json.dumps(metadata), encoding="utf-8")


def test_loads_verified_checkpoint_and_preserves_tied_embeddings(tmp_path):
    config_path, checkpoint_dir = _create_checkpoint(tmp_path)

    model = load_sft_model(
        config_path=config_path,
        checkpoint_dir=checkpoint_dir,
        device="cpu",
    )

    assert model.vocab_size == 64
    assert model.context_length == 32
    assert model.count_parameters() > 0
    assert model.output_projection.weight is (
        model.embeddings.token_embeddings.weight
    )
    assert next(model.parameters()).device.type == "cpu"

    assert all(
        torch.isfinite(parameter).all().item()
        for parameter in model.parameters()
    )


def test_loads_checkpoint_with_untied_embeddings(tmp_path):
    config_path, checkpoint_dir = _create_checkpoint(
        tmp_path,
        tie_embeddings=False,
    )

    model = load_sft_model(
        config_path=config_path,
        checkpoint_dir=checkpoint_dir,
        device="cpu",
    )

    assert model.tie_embeddings is False
    assert model.output_projection.weight is not (
        model.embeddings.token_embeddings.weight
    )


def test_rejects_configuration_mismatch(tmp_path):
    config_path, checkpoint_dir = _create_checkpoint(tmp_path)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["d_model"] = 64
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="configuration does not match"):
        load_sft_model(config_path, checkpoint_dir, device="cpu")


def test_rejects_corrupted_checkpoint_weights(tmp_path):
    config_path, checkpoint_dir = _create_checkpoint(tmp_path)

    weights_path = checkpoint_dir / "model.safetensors"
    contents = bytearray(weights_path.read_bytes())
    contents[-1] ^= 0x01
    weights_path.write_bytes(contents)

    with pytest.raises(ValueError, match="SHA-256"):
        load_sft_model(config_path, checkpoint_dir, device="cpu")


def test_rejects_incorrect_checkpoint_file_size(tmp_path):
    config_path, checkpoint_dir = _create_checkpoint(tmp_path)

    metadata = _read_metadata(checkpoint_dir)
    metadata["weights"]["size_bytes"] += 1
    _write_metadata(checkpoint_dir, metadata)

    with pytest.raises(ValueError, match="file size"):
        load_sft_model(config_path, checkpoint_dir, device="cpu")


def test_rejects_unsupported_checkpoint_architecture(tmp_path):
    config_path, checkpoint_dir = _create_checkpoint(tmp_path)

    metadata = _read_metadata(checkpoint_dir)
    metadata["architecture"] = "unknown_architecture"
    _write_metadata(checkpoint_dir, metadata)

    with pytest.raises(ValueError, match="architecture"):
        load_sft_model(config_path, checkpoint_dir, device="cpu")


def test_rejects_unsafe_checkpoint_filename(tmp_path):
    config_path, checkpoint_dir = _create_checkpoint(tmp_path)

    metadata = _read_metadata(checkpoint_dir)
    metadata["weights"]["file"] = "../model.safetensors"
    _write_metadata(checkpoint_dir, metadata)

    with pytest.raises(ValueError, match="filename"):
        load_sft_model(config_path, checkpoint_dir, device="cpu")


def test_rejects_incorrect_parameter_count(tmp_path):
    config_path, checkpoint_dir = _create_checkpoint(tmp_path)

    metadata = _read_metadata(checkpoint_dir)
    metadata["parameter_count"] += 1
    _write_metadata(checkpoint_dir, metadata)

    with pytest.raises(ValueError, match="parameter count"):
        load_sft_model(config_path, checkpoint_dir, device="cpu")


def test_rejects_cuda_when_unavailable(tmp_path, monkeypatch):
    config_path, checkpoint_dir = _create_checkpoint(tmp_path)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA"):
        load_sft_model(
            config_path=config_path,
            checkpoint_dir=checkpoint_dir,
            device="cuda",
        )
