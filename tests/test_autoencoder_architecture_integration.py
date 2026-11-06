import pytest
import torch
from torch import nn

from core.architectures.autoencoder import (
    Autoencoder,
    AutoencoderArchitecture,
    VAEArchitecture,
    VariationalAutoencoder,
)
from core.initialization import (
    BUILTIN_ARCHITECTURES,
    initialize_architecture_registry,
    register_builtin_architectures,
)
from core.registry import ArchitectureRegistry


@pytest.fixture
def config():
    return {
        "input_dim": 20,
        "latent_dim": 5,
        "hidden_dim": 16,
    }


def test_autoencoder_and_vae_are_builtin_architectures():
    names = {
        architecture.architecture_name
        for architecture in BUILTIN_ARCHITECTURES
    }

    assert "autoencoder" in names
    assert "vae" in names


def test_autoencoder_and_vae_are_registered():
    registry = initialize_architecture_registry()

    assert registry.is_registered("autoencoder")
    assert registry.is_registered("vae")


def test_autoencoder_adapter_can_be_retrieved():
    registry = initialize_architecture_registry()

    architecture = registry.get("autoencoder")

    assert isinstance(architecture, AutoencoderArchitecture)


def test_vae_adapter_can_be_retrieved():
    registry = initialize_architecture_registry()

    architecture = registry.get("vae")

    assert isinstance(architecture, VAEArchitecture)


def test_registry_builds_autoencoder(config):
    registry = initialize_architecture_registry()

    model = registry.build_model("autoencoder", config)

    assert isinstance(model, Autoencoder)
    assert isinstance(model, nn.Module)
    assert model.input_dim == config["input_dim"]
    assert model.latent_dim == config["latent_dim"]


def test_registry_builds_vae(config):
    registry = initialize_architecture_registry()

    model = registry.build_model("vae", config)

    assert isinstance(model, VariationalAutoencoder)
    assert isinstance(model, nn.Module)
    assert model.input_dim == config["input_dim"]
    assert model.latent_dim == config["latent_dim"]


def test_registry_built_autoencoder_runs(config):
    registry = initialize_architecture_registry()
    model = registry.build_model("autoencoder", config)

    data = torch.randn(4, config["input_dim"])
    reconstruction = model(data)

    assert reconstruction.shape == data.shape
    assert torch.isfinite(reconstruction).all()


def test_registry_built_vae_runs(config):
    registry = initialize_architecture_registry()
    model = registry.build_model("vae", config)

    data = torch.randn(4, config["input_dim"])
    reconstruction, mean, log_variance = model(data)

    assert reconstruction.shape == data.shape
    assert mean.shape == (4, config["latent_dim"])
    assert log_variance.shape == (4, config["latent_dim"])
    assert torch.isfinite(reconstruction).all()
    assert torch.isfinite(mean).all()
    assert torch.isfinite(log_variance).all()


def test_registry_built_autoencoder_supports_training(config):
    registry = initialize_architecture_registry()
    model = registry.build_model("autoencoder", config)

    data = torch.randn(4, config["input_dim"])
    reconstruction = model(data)
    loss = model.reconstruction_loss(data, reconstruction)

    assert loss.ndim == 0
    assert torch.isfinite(loss)

    loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]

    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_registry_built_vae_supports_training(config):
    registry = initialize_architecture_registry()
    model = registry.build_model("vae", config)

    data = torch.randn(4, config["input_dim"])
    reconstruction, mean, log_variance = model(data)

    total_loss, reconstruction_loss, kl_loss = model.loss_function(
        reconstruction,
        data,
        mean,
        log_variance,
    )

    assert total_loss.ndim == 0
    assert reconstruction_loss.ndim == 0
    assert kl_loss.ndim == 0
    assert torch.isfinite(total_loss)
    assert torch.isfinite(reconstruction_loss)
    assert torch.isfinite(kl_loss)

    total_loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]

    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_registry_built_vae_supports_sampling(config):
    registry = initialize_architecture_registry()
    model = registry.build_model("vae", config)

    generated = model.sample(4)

    assert generated.shape == (4, config["input_dim"])
    assert torch.isfinite(generated).all()


def test_autoencoder_and_vae_register_in_custom_registry():
    registry = ArchitectureRegistry()

    register_builtin_architectures(registry)

    assert registry.is_registered("autoencoder")
    assert registry.is_registered("vae")

    first_registration = registry.list_architectures()
    register_builtin_architectures(registry)

    assert registry.list_architectures() == first_registration


@pytest.mark.parametrize(
    "invalid_config",
    [
        None,
        [],
        {},
        {"input_dim": 20, "hidden_dim": 16},
        {"latent_dim": 5, "hidden_dim": 16},
        {"input_dim": True, "latent_dim": 5},
        {"input_dim": 20, "latent_dim": False},
        {"input_dim": 20.0, "latent_dim": 5},
        {"input_dim": 20, "latent_dim": 5.0},
        {"input_dim": 0, "latent_dim": 1},
        {"input_dim": -1, "latent_dim": 1},
        {"input_dim": 20, "latent_dim": 0},
        {"input_dim": 20, "latent_dim": -1},
        {"input_dim": 5, "latent_dim": 5},
        {"input_dim": 5, "latent_dim": 6},
        {"input_dim": 20, "latent_dim": 5, "hidden_dim": 0},
        {"input_dim": 20, "latent_dim": 5, "hidden_dim": -1},
        {"input_dim": 20, "latent_dim": 5, "hidden_dim": 8.5},
    ],
)
@pytest.mark.parametrize("architecture_name", ["autoencoder", "vae"])
def test_registry_rejects_invalid_configurations(
    invalid_config,
    architecture_name,
):
    registry = initialize_architecture_registry()

    with pytest.raises(ValueError):
        registry.build_model(architecture_name, invalid_config)


@pytest.mark.parametrize("architecture_name", ["autoencoder", "vae"])
def test_registry_uses_default_hidden_dimension(architecture_name):
    registry = initialize_architecture_registry()

    model = registry.build_model(
        architecture_name,
        {
            "input_dim": 20,
            "latent_dim": 5,
        },
    )

    assert isinstance(model, nn.Module)
    assert model.input_dim == 20
    assert model.latent_dim == 5
