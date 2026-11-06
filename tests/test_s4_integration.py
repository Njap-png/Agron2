import pytest
import torch

from core.initialization import (
    BUILTIN_ARCHITECTURES,
    initialize_architecture_registry,
    register_builtin_architectures,
)
from core.registry import ArchitectureRegistry
from core.architectures.s4 import AgronS4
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
        "num_experts": 4,
        "top_k": 2,
        "kernel_size": 3,
        "dilation_base": 2,
        "activation": "gelu",
        "layer_type": "attention",
    }


def create_coordinator(mode="specialist", fusion_method="learned"):
    return NeuralNetworkCoordinator(
        config=small_config(),
        mode=mode,
        fusion_method=fusion_method,
    )


def test_builtin_registry_contains_s4():
    registry = initialize_architecture_registry()

    assert registry.is_registered("s4")


def test_isolated_registry_registers_s4():
    registry = ArchitectureRegistry()

    register_builtin_architectures(registry)

    assert registry.is_registered("s4")


def test_registry_builds_s4_model():
    registry = initialize_architecture_registry()
    model = registry.build_model("s4", small_config())

    assert isinstance(model, AgronS4)
    assert model.output_dimension == 16


def test_s4_is_in_builtin_architecture_list():
    names = {
        architecture.architecture_name
        for architecture in BUILTIN_ARCHITECTURES
    }

    assert "s4" in names


def test_coordinator_includes_s4():
    coordinator = create_coordinator()

    assert "s4" in coordinator.available_architectures()
    assert isinstance(coordinator.encoders["s4"], AgronS4)
    assert "s4" in coordinator.specialist_output_heads


def test_s4_specialist_encode_shape():
    coordinator = create_coordinator()
    tokens = torch.randint(0, 64, (2, 8))

    hidden = coordinator.encode(tokens, specialist="s4")

    assert hidden.shape == (2, 8, 16)
    assert torch.isfinite(hidden).all()


def test_s4_specialist_forward_logits_shape():
    coordinator = create_coordinator()
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens, specialist="s4")

    assert output.logits.shape == (2, 8, 64)
    assert output.hidden_states.shape == (2, 8, 16)
    assert torch.isfinite(output.logits).all()


def test_s4_specialist_gradient_flow():
    coordinator = create_coordinator()
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens, specialist="s4")
    output.logits.square().mean().backward()

    gradients = [
        parameter.grad
        for parameter in coordinator.encoders["s4"].parameters()
        if parameter.requires_grad
    ]

    assert gradients
    assert all(gradient is not None for gradient in gradients)
    assert all(
        torch.isfinite(gradient).all()
        for gradient in gradients
    )
    assert any(
        torch.count_nonzero(gradient) > 0
        for gradient in gradients
    )

    head_gradient = (
        coordinator.specialist_output_heads["s4"].weight.grad
    )

    assert head_gradient is not None
    assert torch.isfinite(head_gradient).all()
    assert torch.count_nonzero(head_gradient) > 0


@pytest.mark.parametrize("fusion_method", ["learned", "attention", "both"])
def test_s4_participates_in_collaborative_fusion(fusion_method):
    coordinator = create_coordinator(
        mode="collaborative",
        fusion_method=fusion_method,
    )

    tokens = torch.randint(0, 64, (2, 8))
    hidden = coordinator.encode(tokens)

    assert hidden.shape == (2, 8, 16)
    assert torch.isfinite(hidden).all()


@pytest.mark.parametrize("fusion_method", ["learned", "attention", "both"])
def test_collaborative_forward_with_s4(fusion_method):
    coordinator = create_coordinator(
        mode="collaborative",
        fusion_method=fusion_method,
    )

    tokens = torch.randint(0, 64, (2, 8))
    output = coordinator(tokens)

    assert output.logits.shape == (2, 8, 64)
    assert output.hidden_states.shape == (2, 8, 16)
    assert torch.isfinite(output.logits).all()


def test_collaborative_gradient_flows_through_s4():
    coordinator = create_coordinator(
        mode="collaborative",
        fusion_method="learned",
    )

    tokens = torch.randint(0, 64, (2, 8))
    output = coordinator(tokens)
    output.logits.square().mean().backward()

    gradients = [
        parameter.grad
        for parameter in coordinator.encoders["s4"].parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]

    assert gradients
    assert any(
        torch.count_nonzero(gradient) > 0
        for gradient in gradients
    )
    assert all(
        torch.isfinite(gradient).all()
        for gradient in gradients
    )


def test_coordinator_can_select_s4_specialist():
    coordinator = create_coordinator()
    tokens = torch.randint(0, 64, (2, 8))

    coordinator.set_mode("specialist")
    output = coordinator(tokens, specialist="s4")

    assert output.logits.shape == (2, 8, 64)
