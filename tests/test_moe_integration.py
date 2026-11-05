import pytest
import torch

from core.initialization import (
    initialize_architecture_registry,
    register_builtin_architectures,
)
from core.registry import ArchitectureRegistry
from core.architectures.moe.model import AgronMoE
from core.collaboration.coordinator import NeuralNetworkCoordinator
from core.interfaces import ModelOutput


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
        "dropout": 0.0,
        "num_experts": 4,
        "top_k": 2,
    }


def create_coordinator(mode="specialist", fusion_method="learned"):
    return NeuralNetworkCoordinator(
        config=small_config(),
        mode=mode,
        fusion_method=fusion_method,
    )


def test_builtin_registry_contains_moe():
    registry = initialize_architecture_registry()
    assert registry.is_registered("moe")


def test_isolated_registry_registers_moe():
    registry = ArchitectureRegistry()
    register_builtin_architectures(registry)
    assert registry.is_registered("moe")


def test_registry_builds_moe_model():
    registry = initialize_architecture_registry()
    model = registry.build_model("moe", small_config())
    assert isinstance(model, AgronMoE)


def test_coordinator_includes_moe():
    coordinator = create_coordinator()
    assert "moe" in coordinator.available_architectures()
    assert isinstance(coordinator.encoders["moe"], AgronMoE)


def test_moe_specialist_encode_shape():
    coordinator = create_coordinator()
    tokens = torch.randint(0, 64, (2, 8))

    hidden = coordinator.encode(tokens, specialist="moe")

    assert hidden.shape == (2, 8, 16)
    assert torch.isfinite(hidden).all()


def test_moe_specialist_forward_returns_auxiliary_loss():
    coordinator = create_coordinator()
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens, specialist="moe")

    assert output.logits.shape == (2, 8, 64)
    assert output.hidden_states.shape == (2, 8, 16)
    assert output.auxiliary_loss is not None
    assert output.auxiliary_loss.numel() == 1
    assert torch.isfinite(output.auxiliary_loss)


def test_moe_specialist_gradient_flow():
    coordinator = create_coordinator()
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens, specialist="moe")
    loss = output.logits.square().mean() + output.auxiliary_loss
    loss.backward()

    moe = coordinator.encoders["moe"]

    embedding_gradients = moe.embedding.weight.grad
    router_gradients = [
        parameter.grad
        for parameter in moe.router.parameters()
    ]
    expert_gradients = [
        parameter.grad
        for parameter in moe.experts.parameters()
    ]

    assert embedding_gradients is not None
    assert torch.isfinite(embedding_gradients).all()
    assert torch.count_nonzero(embedding_gradients) > 0

    assert any(
        gradient is not None and torch.count_nonzero(gradient) > 0
        for gradient in router_gradients
    )

    assert any(
        gradient is not None and torch.count_nonzero(gradient) > 0
        for gradient in expert_gradients
    )

    assert coordinator.specialist_output_heads["moe"].weight.grad is not None


@pytest.mark.parametrize(
    "fusion_method",
    ["learned", "attention", "both"],
)
def test_moe_participates_in_collaborative_fusion(fusion_method):
    coordinator = create_coordinator(
        mode="collaborative",
        fusion_method=fusion_method,
    )
    tokens = torch.randint(0, 64, (2, 8))

    hidden = coordinator.encode(tokens)

    assert hidden.shape == (2, 8, 16)
    assert torch.isfinite(hidden).all()


@pytest.mark.parametrize(
    "fusion_method",
    ["learned", "attention", "both"],
)
def test_collaborative_forward_preserves_moe_auxiliary_loss(
    fusion_method,
):
    coordinator = create_coordinator(
        mode="collaborative",
        fusion_method=fusion_method,
    )
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens)

    assert output.logits.shape == (2, 8, 64)
    assert output.hidden_states.shape == (2, 8, 16)
    assert output.auxiliary_loss is not None
    assert torch.isfinite(output.auxiliary_loss)


def test_collaborative_gradient_flows_through_moe():
    coordinator = create_coordinator(
        mode="collaborative",
        fusion_method="learned",
    )
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens)
    loss = output.logits.square().mean() + output.auxiliary_loss
    loss.backward()

    moe = coordinator.encoders["moe"]

    assert moe.embedding.weight.grad is not None
    assert torch.count_nonzero(moe.embedding.weight.grad) > 0

    assert any(
        parameter.grad is not None
        and torch.count_nonzero(parameter.grad) > 0
        for parameter in moe.router.parameters()
    )

    assert any(
        parameter.grad is not None
        and torch.count_nonzero(parameter.grad) > 0
        for parameter in moe.experts.parameters()
    )


def test_non_moe_specialist_has_no_auxiliary_loss():
    coordinator = create_coordinator()
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens, specialist="mamba")

    assert output.auxiliary_loss is None


def test_model_output_remains_backward_compatible():
    logits = torch.randn(2, 4, 64)

    output = ModelOutput(logits=logits)

    assert output.logits is logits
    assert output.hidden_states is None
    assert output.auxiliary_loss is None
    assert output.to_dict()["auxiliary_loss"] is None


def test_model_output_stores_auxiliary_loss():
    logits = torch.randn(2, 4, 64)
    auxiliary_loss = torch.tensor(0.25)

    output = ModelOutput(
        logits=logits,
        auxiliary_loss=auxiliary_loss,
    )

    assert output.auxiliary_loss is auxiliary_loss
    assert output.to_dict()["auxiliary_loss"] is auxiliary_loss


def test_model_output_rejects_non_tensor_auxiliary_loss():
    logits = torch.randn(2, 4, 64)

    with pytest.raises(TypeError, match="auxiliary_loss"):
        ModelOutput(
            logits=logits,
            auxiliary_loss=0.25,
        )


def test_model_output_rejects_non_scalar_auxiliary_loss():
    logits = torch.randn(2, 4, 64)

    with pytest.raises(ValueError, match="exactly one element"):
        ModelOutput(
            logits=logits,
            auxiliary_loss=torch.tensor([0.1, 0.2]),
        )
