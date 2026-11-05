import pytest
import torch

from core.initialization import initialize_architecture_registry
from core.registry import ArchitectureRegistry
from core.architectures.mamba.model import AgronMamba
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
        "dropout": 0.0,
    }


def create_coordinator(mode="specialist", fusion_method="learned"):
    return NeuralNetworkCoordinator(
        config=small_config(),
        mode=mode,
        fusion_method=fusion_method,
    )


def test_builtin_registry_contains_mamba():
    registry = initialize_architecture_registry()

    assert registry.is_registered("mamba")


def test_isolated_registry_registers_mamba():
    registry = ArchitectureRegistry()

    from core.initialization import register_builtin_architectures

    register_builtin_architectures(registry)

    assert registry.is_registered("mamba")


def test_registry_builds_mamba_model():
    registry = initialize_architecture_registry()
    model = registry.build_model("mamba", small_config())

    assert isinstance(model, AgronMamba)


def test_coordinator_includes_mamba():
    coordinator = create_coordinator()

    assert "mamba" in coordinator.available_architectures()
    assert isinstance(coordinator.encoders["mamba"], AgronMamba)


def test_mamba_specialist_encode_shape():
    coordinator = create_coordinator(mode="specialist")
    tokens = torch.randint(0, 64, (2, 8))

    hidden = coordinator.encode(
        tokens,
        specialist="mamba",
    )

    assert hidden.shape == (2, 8, 16)
    assert torch.isfinite(hidden).all()


def test_mamba_specialist_forward_logits_shape():
    coordinator = create_coordinator(mode="specialist")
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(
        tokens,
        specialist="mamba",
    )

    assert output.logits.shape == (2, 8, 64)
    assert output.hidden_states.shape == (2, 8, 16)


def test_mamba_specialist_gradient_flow():
    coordinator = create_coordinator(mode="specialist")
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(
        tokens,
        specialist="mamba",
    )

    output.logits.square().mean().backward()

    embedding_gradient = (
        coordinator.encoders["mamba"]
        .token_embedding.embedding.weight.grad
    )

    assert embedding_gradient is not None
    assert torch.isfinite(embedding_gradient).all()

    assert coordinator.specialist_output_heads["mamba"].weight.grad is not None


@pytest.mark.parametrize("fusion_method", ["learned", "attention", "both"])
def test_mamba_participates_in_collaborative_fusion(fusion_method):
    coordinator = create_coordinator(
        mode="collaborative",
        fusion_method=fusion_method,
    )

    tokens = torch.randint(0, 64, (2, 8))

    hidden = coordinator.encode(tokens)

    assert hidden.shape == (2, 8, 16)
    assert torch.isfinite(hidden).all()


@pytest.mark.parametrize("fusion_method", ["learned", "attention", "both"])
def test_collaborative_forward_with_mamba(fusion_method):
    coordinator = create_coordinator(
        mode="collaborative",
        fusion_method=fusion_method,
    )

    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens)

    assert output.logits.shape == (2, 8, 64)
    assert output.hidden_states.shape == (2, 8, 16)


def test_collaborative_gradient_flows_through_mamba():
    coordinator = create_coordinator(
        mode="collaborative",
        fusion_method="learned",
    )

    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens)
    output.logits.square().mean().backward()

    mamba_gradient = (
        coordinator.encoders["mamba"]
        .token_embedding.embedding.weight.grad
    )

    assert mamba_gradient is not None
    assert torch.isfinite(mamba_gradient).all()
    assert torch.count_nonzero(mamba_gradient) > 0


def test_coordinator_can_switch_to_mamba_specialist():
    coordinator = create_coordinator(mode="specialist")
    tokens = torch.randint(0, 64, (2, 8))

    coordinator.set_mode("specialist")
    output = coordinator(tokens, specialist="mamba")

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
        coordinator.encode(tokens, specialist="mamba")
