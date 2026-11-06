import torch
from torch import nn

from core.initialization import (
    BUILTIN_ARCHITECTURES,
    initialize_architecture_registry,
    register_builtin_architectures,
)
from core.registry import ArchitectureRegistry, architecture_registry
from core.architectures.diffusion import DiffusionModel


def test_diffusion_is_in_builtin_architectures():
    names = [
        architecture.architecture_name
        for architecture in BUILTIN_ARCHITECTURES
    ]

    assert "diffusion" in names


def test_diffusion_is_registered_in_shared_registry():
    registry = initialize_architecture_registry()

    assert registry is architecture_registry
    assert registry.is_registered("diffusion")


def test_diffusion_can_be_retrieved_from_registry():
    registry = initialize_architecture_registry()

    architecture = registry.get("diffusion")

    assert architecture.architecture_name == "diffusion"


def test_diffusion_model_can_be_built_through_registry():
    registry = initialize_architecture_registry()

    model = registry.build_model(
        "diffusion",
        {
            "input_channels": 2,
            "hidden_channels": 8,
            "time_embedding_dim": 16,
            "num_residual_blocks": 1,
            "num_timesteps": 8,
        },
    )

    assert isinstance(model, DiffusionModel)
    assert isinstance(model, nn.Module)
    assert model.input_channels == 2
    assert model.num_timesteps == 8


def test_registry_built_diffusion_model_supports_training():
    registry = initialize_architecture_registry()

    model = registry.build_model(
        "diffusion",
        {
            "input_channels": 1,
            "hidden_channels": 8,
            "time_embedding_dim": 16,
            "num_residual_blocks": 1,
            "num_timesteps": 8,
        },
    )

    samples = torch.randn(2, 1, 16)
    loss = model.training_loss(samples)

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


def test_registry_built_diffusion_model_supports_sampling():
    registry = initialize_architecture_registry()

    model = registry.build_model(
        "diffusion",
        {
            "input_channels": 1,
            "hidden_channels": 8,
            "time_embedding_dim": 16,
            "num_residual_blocks": 1,
            "num_timesteps": 4,
        },
    )

    generated = model.sample(
        batch_size=2,
        sequence_length=12,
        generator=torch.Generator().manual_seed(42),
    )

    assert generated.shape == (2, 1, 12)
    assert torch.isfinite(generated).all()


def test_builtin_registration_is_idempotent():
    registry = ArchitectureRegistry()

    register_builtin_architectures(registry)
    first_registration = registry.list_architectures()

    register_builtin_architectures(registry)
    second_registration = registry.list_architectures()

    assert first_registration == second_registration
    assert "diffusion" in second_registration
