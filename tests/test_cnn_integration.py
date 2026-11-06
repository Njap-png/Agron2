import pytest
import torch

from core.initialization import (
    initialize_architecture_registry,
    register_builtin_architectures,
)
from core.registry import ArchitectureRegistry
from core.architectures.cnn.model import AgronCNN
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
        "num_experts": 4,
        "top_k": 2,
        "kernel_size": 3,
        "dilation_base": 2,
        "activation": "gelu",
    }


def create_coordinator(mode="specialist", fusion_method="learned"):
    return NeuralNetworkCoordinator(
        config=small_config(),
        mode=mode,
        fusion_method=fusion_method,
    )


def test_builtin_registry_contains_cnn():
    registry = initialize_architecture_registry()
    assert registry.is_registered("cnn")


def test_isolated_registry_registers_cnn():
    registry = ArchitectureRegistry()
    register_builtin_architectures(registry)
    assert registry.is_registered("cnn")


def test_registry_builds_cnn_model():
    registry = initialize_architecture_registry()
    model = registry.build_model("cnn", small_config())
    assert isinstance(model, AgronCNN)


def test_coordinator_includes_cnn():
    coordinator = create_coordinator()

    assert "cnn" in coordinator.available_architectures()
    assert isinstance(coordinator.encoders["cnn"], AgronCNN)
    assert "cnn" in coordinator.specialist_output_heads


def test_coordinator_exposes_all_twelve_architectures():
    coordinator = create_coordinator()

    expected = {
        "transformer",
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
    }

    assert set(coordinator.available_architectures()) == expected


def test_cnn_specialist_encode_shape():
    coordinator = create_coordinator()
    tokens = torch.randint(0, 64, (2, 8))

    hidden = coordinator.encode(tokens, specialist="cnn")

    assert hidden.shape == (2, 8, 16)
    assert torch.isfinite(hidden).all()


def test_cnn_specialist_forward_shape():
    coordinator = create_coordinator()
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens, specialist="cnn")

    assert output.logits.shape == (2, 8, 64)
    assert output.hidden_states.shape == (2, 8, 16)
    assert output.auxiliary_loss is None
    assert torch.isfinite(output.logits).all()


def test_cnn_specialist_gradient_flow():
    coordinator = create_coordinator()
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens, specialist="cnn")
    loss = output.logits.square().mean()
    loss.backward()

    cnn = coordinator.encoders["cnn"]

    assert cnn.token_embedding.embedding.weight.grad is not None
    assert torch.isfinite(cnn.token_embedding.embedding.weight.grad).all()
    assert torch.count_nonzero(cnn.token_embedding.embedding.weight.grad) > 0

    assert any(
        parameter.grad is not None
        and torch.count_nonzero(parameter.grad) > 0
        for parameter in cnn.layers.parameters()
    )

    assert coordinator.specialist_output_heads["cnn"].weight.grad is not None
    assert torch.count_nonzero(
        coordinator.specialist_output_heads["cnn"].weight.grad
    ) > 0


@pytest.mark.parametrize(
    "fusion_method",
    ["learned", "attention", "both"],
)
def test_cnn_participates_in_collaborative_fusion(fusion_method):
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
def test_collaborative_forward_includes_cnn(fusion_method):
    coordinator = create_coordinator(
        mode="collaborative",
        fusion_method=fusion_method,
    )
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens)

    assert output.logits.shape == (2, 8, 64)
    assert output.hidden_states.shape == (2, 8, 16)
    assert output.auxiliary_loss is not None
    assert torch.isfinite(output.logits).all()
    assert torch.isfinite(output.auxiliary_loss)


def test_collaborative_gradient_flows_through_cnn():
    coordinator = create_coordinator(
        mode="collaborative",
        fusion_method="learned",
    )
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens)
    loss = output.logits.square().mean() + output.auxiliary_loss
    loss.backward()

    cnn = coordinator.encoders["cnn"]

    assert cnn.token_embedding.embedding.weight.grad is not None
    assert torch.count_nonzero(cnn.token_embedding.embedding.weight.grad) > 0

    assert any(
        parameter.grad is not None
        and torch.count_nonzero(parameter.grad) > 0
        for parameter in cnn.layers.parameters()
    )


def test_cnn_specialist_can_be_selected_without_changing_default():
    coordinator = create_coordinator()
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens, specialist="cnn")

    assert output.logits.shape == (2, 8, 64)
    assert coordinator.default_specialist == "transformer"


def test_cnn_rejects_unknown_specialist_name():
    coordinator = create_coordinator()
    tokens = torch.randint(0, 64, (2, 8))

    with pytest.raises(ValueError, match="Unknown specialist"):
        coordinator(tokens, specialist="unknown")


def test_cnn_specialist_has_no_auxiliary_loss():
    coordinator = create_coordinator()
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens, specialist="cnn")

    assert output.auxiliary_loss is None
