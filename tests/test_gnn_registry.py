import torch

from core.initialization import (
    BUILTIN_ARCHITECTURES,
    initialize_architecture_registry,
)
from core.architectures.gnn import AgronGNN


def test_gnn_is_registered():
    registry = initialize_architecture_registry()

    assert registry.is_registered("gnn")


def test_all_fifteen_builtin_architectures_are_registered():
    registry = initialize_architecture_registry()

    expected = {
        "decoder_transformer",
        "rnn",
        "lstm",
        "gru",
        "mamba",
        "moe",
        "cnn",
        "gnn",
        "rwkv",
        "retnet",
        "hyena",
        "s4",
        "diffusion",
        "autoencoder",
        "vae",
    }

    assert len(BUILTIN_ARCHITECTURES) == 15
    assert set(registry.list_architectures()) >= expected

    for name in expected:
        assert registry.is_registered(name)


def test_registry_constructs_gnn():
    registry = initialize_architecture_registry()

    model = registry.build_model(
        "gnn",
        {
            "vocab_size": 100,
            "d_model": 32,
            "n_layers": 2,
            "num_heads": 4,
            "dropout": 0.0,
        },
    )

    assert isinstance(model, AgronGNN)


def test_registry_constructs_convolution_gnn():
    registry = initialize_architecture_registry()

    model = registry.build_model(
        "gnn",
        {
            "vocab_size": 100,
            "d_model": 32,
            "n_layers": 2,
            "layer_type": "convolution",
            "dropout": 0.0,
        },
    )

    assert isinstance(model, AgronGNN)
    assert model.layer_type == "convolution"


def test_registry_built_gnn_runs():
    registry = initialize_architecture_registry()

    model = registry.build_model(
        "gnn",
        {
            "vocab_size": 100,
            "d_model": 32,
            "n_layers": 2,
            "dropout": 0.0,
        },
    )

    token_ids = torch.randint(0, 100, (2, 6))
    output = model(token_ids)

    assert output.shape == (2, 6, 32)
    assert torch.isfinite(output).all()
