import pytest
import torch

from core.initialization import (
    initialize_architecture_registry,
    register_builtin_architectures,
)
from core.registry import ArchitectureRegistry
from core.architectures.gnn.model import AgronGNN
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
        "layer_type": "attention",
    }


def create_coordinator(mode="specialist", fusion_method="learned"):
    return NeuralNetworkCoordinator(
        config=small_config(),
        mode=mode,
        fusion_method=fusion_method,
    )


def test_builtin_registry_contains_gnn():
    registry = initialize_architecture_registry()

    assert registry.is_registered("gnn")


def test_isolated_registry_registers_gnn():
    registry = ArchitectureRegistry()
    register_builtin_architectures(registry)

    assert registry.is_registered("gnn")


def test_registry_builds_gnn_model():
    registry = initialize_architecture_registry()

    model = registry.build_model("gnn", small_config())

    assert isinstance(model, AgronGNN)


def test_coordinator_includes_gnn():
    coordinator = create_coordinator()

    assert "gnn" in coordinator.available_architectures()
    assert isinstance(coordinator.encoders["gnn"], AgronGNN)
    assert "gnn" in coordinator.specialist_output_heads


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


@pytest.mark.parametrize(
    "layer_type",
    ["attention", "convolution"],
)
def test_gnn_specialist_encode_shape(layer_type):
    config = small_config()
    config["layer_type"] = layer_type

    coordinator = NeuralNetworkCoordinator(
        config=config,
        mode="specialist",
    )

    tokens = torch.randint(0, 64, (2, 8))
    hidden = coordinator.encode(tokens, specialist="gnn")

    assert hidden.shape == (2, 8, 16)
    assert torch.isfinite(hidden).all()


@pytest.mark.parametrize(
    "layer_type",
    ["attention", "convolution"],
)
def test_gnn_specialist_forward_shape(layer_type):
    config = small_config()
    config["layer_type"] = layer_type

    coordinator = NeuralNetworkCoordinator(config=config, mode="specialist")
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens, specialist="gnn")

    assert output.logits.shape == (2, 8, 64)
    assert output.hidden_states.shape == (2, 8, 16)
    assert output.auxiliary_loss is None
    assert torch.isfinite(output.logits).all()


@pytest.mark.parametrize(
    "layer_type",
    ["attention", "convolution"],
)
def test_gnn_specialist_gradient_flow(layer_type):
    config = small_config()
    config["layer_type"] = layer_type

    coordinator = NeuralNetworkCoordinator(config=config, mode="specialist")
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens, specialist="gnn")
    loss = output.logits.square().mean()
    loss.backward()

    gnn = coordinator.encoders["gnn"]

    embedding_gradient = (
        gnn.token_embedding.embedding.weight.grad
    )

    assert embedding_gradient is not None
    assert torch.isfinite(embedding_gradient).all()
    assert torch.count_nonzero(embedding_gradient) > 0

    assert any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        and torch.count_nonzero(parameter.grad) > 0
        for parameter in gnn.layers.parameters()
    )

    head_gradient = (
        coordinator.specialist_output_heads["gnn"].weight.grad
    )

    assert head_gradient is not None
    assert torch.count_nonzero(head_gradient) > 0


@pytest.mark.parametrize(
    "fusion_method",
    ["learned", "attention", "both"],
)
def test_gnn_participates_in_collaborative_fusion(fusion_method):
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
def test_collaborative_forward_includes_gnn(fusion_method):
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


def test_collaborative_gradient_flows_through_gnn():
    coordinator = create_coordinator(
        mode="collaborative",
        fusion_method="learned",
    )

    tokens = torch.randint(0, 64, (2, 8))
    output = coordinator(tokens)

    loss = output.logits.square().mean() + output.auxiliary_loss
    loss.backward()

    gnn = coordinator.encoders["gnn"]

    embedding_gradient = (
        gnn.token_embedding.embedding.weight.grad
    )

    assert embedding_gradient is not None
    assert torch.isfinite(embedding_gradient).all()
    assert torch.count_nonzero(embedding_gradient) > 0

    assert any(
        parameter.grad is not None
        and torch.count_nonzero(parameter.grad) > 0
        for parameter in gnn.layers.parameters()
    )


def test_gnn_specialist_can_be_selected_without_changing_default():
    coordinator = create_coordinator()
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens, specialist="gnn")

    assert output.logits.shape == (2, 8, 64)
    assert coordinator.default_specialist == "transformer"


def test_gnn_specialist_has_no_auxiliary_loss():
    coordinator = create_coordinator()
    tokens = torch.randint(0, 64, (2, 8))

    output = coordinator(tokens, specialist="gnn")

    assert output.auxiliary_loss is None


def test_gnn_rejects_unknown_specialist_name():
    coordinator = create_coordinator()
    tokens = torch.randint(0, 64, (2, 8))

    with pytest.raises(ValueError, match="Unknown specialist"):
        coordinator(tokens, specialist="unknown")
