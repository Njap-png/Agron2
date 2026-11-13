import json

import pytest
import torch
from safetensors.torch import load_file

from training.initialize_model import initialize_model


def _write_config(path, *, tie_embeddings=True):
    config = {
        "model_name": "Agron2-Test",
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
    path.write_text(json.dumps(config), encoding="utf-8")
    return config


def test_same_seed_produces_identical_weights(tmp_path):
    config_path = tmp_path / "config.json"
    _write_config(config_path)

    first = initialize_model(
        config_path=config_path,
        output_dir=tmp_path / "first",
        seed=42,
    )
    second = initialize_model(
        config_path=config_path,
        output_dir=tmp_path / "second",
        seed=42,
    )

    first_weights = load_file(
        str(tmp_path / "first" / "model.safetensors")
    )
    second_weights = load_file(
        str(tmp_path / "second" / "model.safetensors")
    )

    assert first["initialization"]["seed"] == 42
    assert second["initialization"]["seed"] == 42
    assert first_weights.keys() == second_weights.keys()

    for name in first_weights:
        assert torch.equal(first_weights[name], second_weights[name])


def test_different_seeds_produce_different_weights(tmp_path):
    config_path = tmp_path / "config.json"
    _write_config(config_path)

    initialize_model(
        config_path=config_path,
        output_dir=tmp_path / "seed_42",
        seed=42,
    )
    initialize_model(
        config_path=config_path,
        output_dir=tmp_path / "seed_43",
        seed=43,
    )

    first = load_file(str(tmp_path / "seed_42" / "model.safetensors"))
    second = load_file(str(tmp_path / "seed_43" / "model.safetensors"))

    assert any(
        not torch.equal(first[name], second[name])
        for name in first
    )


def test_checkpoint_metadata_and_weights_are_verified(tmp_path):
    config_path = tmp_path / "config.json"
    config = _write_config(config_path)
    output_dir = tmp_path / "initialization"

    metadata = initialize_model(
        config_path=config_path,
        output_dir=output_dir,
        seed=42,
    )

    saved_metadata = json.loads(
        (output_dir / "metadata.json").read_text(encoding="utf-8")
    )

    assert metadata == saved_metadata
    assert metadata["architecture"] == "decoder_transformer"
    assert metadata["model_config"] == config
    assert metadata["parameter_count"] > 0
    assert metadata["weights"]["format"] == "safetensors"
    assert metadata["weights"]["size_bytes"] > 0
    assert len(metadata["weights"]["sha256"]) == 64

    assert metadata["verification"]["all_parameters_finite"] is True
    assert metadata["verification"]["tied_embeddings_preserved"] is True
    assert metadata["verification"]["checkpoint_reload_successful"] is True
    assert metadata["verification"]["all_parameters_match_after_reload"] is True

    assert (output_dir / "model.safetensors").is_file()


@pytest.mark.parametrize("tie_embeddings", [True, False])
def test_embedding_configuration_is_preserved(tmp_path, tie_embeddings):
    config_path = tmp_path / "config.json"
    _write_config(config_path, tie_embeddings=tie_embeddings)

    output_dir = tmp_path / f"tie_{tie_embeddings}"
    metadata = initialize_model(
        config_path=config_path,
        output_dir=output_dir,
        seed=42,
    )

    assert (
        metadata["verification"]["tied_embeddings_preserved"]
        is tie_embeddings
    )


def test_existing_initialization_is_not_overwritten(tmp_path):
    config_path = tmp_path / "config.json"
    _write_config(config_path)
    output_dir = tmp_path / "initialization"

    initialize_model(
        config_path=config_path,
        output_dir=output_dir,
        seed=42,
    )

    original_weights = (
        output_dir / "model.safetensors"
    ).read_bytes()

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        initialize_model(
            config_path=config_path,
            output_dir=output_dir,
            seed=43,
        )

    assert (
        output_dir / "model.safetensors"
    ).read_bytes() == original_weights


@pytest.mark.parametrize(
    "seed",
    [True, -1, 2**63 - 1, 1.5, "42", None],
)
def test_invalid_seeds_are_rejected(tmp_path, seed):
    with pytest.raises(ValueError, match="seed must be an integer"):
        initialize_model(
            config_path=tmp_path / "missing.json",
            output_dir=tmp_path / "output",
            seed=seed,
        )


def test_initialization_preserves_global_random_state(tmp_path):
    config_path = tmp_path / "config.json"
    _write_config(config_path)

    torch.manual_seed(1234)
    state_before = torch.random.get_rng_state().clone()

    initialize_model(
        config_path=config_path,
        output_dir=tmp_path / "initialization",
        seed=42,
    )

    state_after = torch.random.get_rng_state()

    assert torch.equal(state_before, state_after)
