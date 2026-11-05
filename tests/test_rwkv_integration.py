import pytest
import torch

from core.initialization import (
    BUILTIN_ARCHITECTURES,
    initialize_architecture_registry,
    register_builtin_architectures,
)
from core.registry import ArchitectureRegistry
from core.architectures.rwkv import AgronRWKV
from core.collaboration.coordinator import NeuralNetworkCoordinator


def small_config():
    return {
        "vocab_size": 64,
        "d_model": 16,
        "d_ff": 64,
        "context_length": 12,
        "n_layers": 1,
        "state_dimension": 4,
        "expansion_factor": 2,
        "convolution_kernel": 3,
        "dt_rank": 2,
        "n_heads": 4,
        "num_heads": 4,
        "dropout": 0.0,
    }


def create_coordinator(mode="specialist", fusion_method="learned"):
    return NeuralNetworkCoordinator(
        config=small_config(),
        mode=mode,
        fusion_method=fusion_method,
    )


def test_builtin_registry_contains_rwkv():
    registry = initialize_architecture_registry()

    assert registry.is_registered("rwkv")


def test_isolated_registry_registers_rwkv():
    registry = ArchitectureRegistry()

    register_builtin_architectures(registry)

    assert registry.is_registered("rwkv")


def test_registry_builds_rwkv_model():
    registry = initialize_architecture_registry()
    model = registry.build_model("rwkv", small_config())

    assert isinstance(model, AgronRWKV)


def test_rwkv_is_in_builtin_architecture_list():
    names = {
        architecture.architecture_name
        for architecture in BUILTIN_ARCHITECTURES
    }

    assert "rwkv" in names


def test_coordinator_includes_rwkv():
    coordinator = create_coordinator()

    assert "rwkv" in coordinator.available_architectures()
    assert isinstance(coordinator.encoders["rwkv"], AgronRWKV)
    assert "rwkv" in coordinator.specialist_output_heads


def test_rwkv_specialist_encode_shape():
    coordinator = create_coordinator(mode="specialist")
    tokens = torch.randint(0, 64, (2, 8))

    hidden = coordinator.encode(tokens, specialist="rwkv")

    assert hidden.shape == (2, 8, 16)
    assert torch.isfinite(hidden).all()


def test_rwkv_specialist_forward_logits_shape():
    coordinator = create_coordinator(mode="specialist")
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens, specialist="rwkv")

    assert output.logits.shape == (2, 8, 64)
    assert output.hidden_states.shape == (2, 8, 16)
    assert torch.isfinite(output.logits).all()


def test_rwkv_specialist_gradient_flow():
    coordinator = create_coordinator(mode="specialist")
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens, specialist="rwkv")
    output.logits.square().mean().backward()

    gradients = [
        parameter.grad
        for parameter in coordinator.encoders["rwkv"].parameters()
        if parameter.requires_grad
    ]

    assert any(gradient is not None for gradient in gradients)
    assert all(
        torch.isfinite(gradient).all()
        for gradient in gradients
        if gradient is not None
    )

    head_gradient = coordinator.specialist_output_heads["rwkv"].weight.grad
    assert head_gradient is not None
    assert torch.isfinite(head_gradient).all()


@pytest.mark.parametrize("fusion_method", ["learned", "attention", "both"])
def test_rwkv_participates_in_collaborative_fusion(fusion_method):
    coordinator = create_coordinator(
        mode="collaborative",
        fusion_method=fusion_method,
    )

    tokens = torch.randint(0, 64, (2, 8))
    hidden = coordinator.encode(tokens)

    assert hidden.shape == (2, 8, 16)
    assert torch.isfinite(hidden).all()


@pytest.mark.parametrize("fusion_method", ["learned", "attention", "both"])
def test_collaborative_forward_with_rwkv(fusion_method):
    coordinator = create_coordinator(
        mode="collaborative",
        fusion_method=fusion_method,
    )

    tokens = torch.randint(0, 64, (2, 8))
    output = coordinator(tokens)

    assert output.logits.shape == (2, 8, 64)
    assert output.hidden_states.shape == (2, 8, 16)
    assert torch.isfinite(output.logits).all()


def test_collaborative_gradient_flows_through_rwkv():
    coordinator = create_coordinator(
        mode="collaborative",
        fusion_method="learned",
    )

    tokens = torch.randint(0, 64, (2, 8))
    output = coordinator(tokens)
    output.logits.square().mean().backward()

    gradients = [
        parameter.grad
        for parameter in coordinator.encoders["rwkv"].parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]

    assert gradients
    assert any(torch.count_nonzero(gradient) > 0 for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_coordinator_can_switch_to_rwkv_specialist():
    coordinator = create_coordinator(mode="specialist")
    tokens = torch.randint(0, 64, (2, 8))

    coordinator.set_mode("specialist")
    output = coordinator(tokens, specialist="rwkv")

    assert output.logits.shape == (2, 8, 64)


def test_coordinator_rejects_unknown_specialist():
    coordinator = create_coordinator(mode="specialist")
    tokens = torch.randint(0, 64, (2, 8))

    with pytest.raises(ValueError, match="Unknown specialist architecture"):
        coordinator.encode(tokens, specialist="unknown")


def test_coordinator_rejects_sequence_beyond_context():
    coordinator = create_coordinator(mode="specialist")
    tokens = torch.randint(0, 64, (2, 13))

    with pytest.raises(ValueError, match="exceeds context length"):
        coordinator.encode(tokens, specialist="rwkv")
