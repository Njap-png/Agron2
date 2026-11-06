import pytest
import torch

from core.architectures.hybrid import HybridArchitecture
from core.collaboration.coordinator import NeuralNetworkCoordinator
from core.initialization import initialize_architecture_registry


@pytest.fixture
def hybrid_config():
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


@pytest.fixture
def hybrid_model(hybrid_config):
    registry = initialize_architecture_registry()
    return registry.build_model("hybrid", hybrid_config)


def test_hybrid_is_registered_and_constructed(hybrid_config):
    registry = initialize_architecture_registry()

    assert registry.is_registered("hybrid")

    model = registry.build_model("hybrid", hybrid_config)

    assert isinstance(model, NeuralNetworkCoordinator)


def test_hybrid_has_all_twelve_specialists(hybrid_model):
    expected = {
        "transformer", "rnn", "lstm", "gru",
        "mamba", "moe", "cnn", "gnn",
        "rwkv", "retnet", "hyena", "s4",
    }

    assert set(hybrid_model.available_architectures()) == expected


def test_hybrid_default_configuration(hybrid_model):
    assert hybrid_model.mode == "collaborative"
    assert hybrid_model.fusion_method == "learned"
    assert hybrid_model.default_specialist == "transformer"


def test_hybrid_specialist_forward(hybrid_model):
    token_ids = torch.randint(0, 64, (2, 6))

    output = hybrid_model(
        token_ids,
        mode="specialist",
        specialist="transformer",
    )

    assert output.logits.shape == (2, 6, 64)
    assert output.hidden_states.shape == (2, 6, 16)
    assert torch.isfinite(output.logits).all()
    assert torch.isfinite(output.hidden_states).all()


def test_hybrid_supports_multiple_specialists(hybrid_model):
    token_ids = torch.randint(0, 64, (2, 6))

    for specialist in ("rnn", "gru", "moe"):
        output = hybrid_model(
            token_ids,
            mode="specialist",
            specialist=specialist,
        )

        assert output.logits.shape == (2, 6, 64)
        assert output.hidden_states.shape == (2, 6, 16)
        assert torch.isfinite(output.logits).all()


@pytest.mark.parametrize("method", ["learned", "attention", "both"])
def test_hybrid_collaborative_fusion_methods(
    hybrid_config,
    method,
):
    hybrid_config["fusion_method"] = method
    model = initialize_architecture_registry().build_model(
        "hybrid",
        hybrid_config,
    )

    token_ids = torch.randint(0, 64, (2, 6))
    output = model(token_ids)

    assert output.logits.shape == (2, 6, 64)
    assert output.hidden_states.shape == (2, 6, 16)
    assert torch.isfinite(output.logits).all()
    assert torch.isfinite(output.hidden_states).all()


def test_hybrid_preserves_moe_auxiliary_loss(hybrid_model):
    token_ids = torch.randint(0, 64, (2, 6))

    output = hybrid_model(token_ids)

    assert output.auxiliary_loss is not None
    assert output.auxiliary_loss.numel() == 1
    assert torch.isfinite(output.auxiliary_loss).all()


def test_hybrid_gradient_flow(hybrid_model):
    token_ids = torch.randint(0, 64, (2, 6))
    output = hybrid_model(token_ids)

    loss = output.logits.square().mean()

    if output.auxiliary_loss is not None:
        loss = loss + output.auxiliary_loss

    loss.backward()

    encoder_gradients = [
        parameter.grad
        for parameter in hybrid_model.encoders["transformer"].parameters()
        if parameter.grad is not None
    ]

    fusion_gradients = [
        parameter.grad
        for parameter in hybrid_model.fusion.parameters()
        if parameter.grad is not None
    ]

    assert encoder_gradients
    assert fusion_gradients
    assert any(torch.isfinite(grad).all() for grad in encoder_gradients)
    assert any(torch.isfinite(grad).all() for grad in fusion_gradients)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("mode", "invalid"),
        ("fusion_method", "invalid"),
        ("default_specialist", "invalid"),
        ("dropout", 1.0),
        ("n_heads", 0),
        ("d_model", 15),
        ("vocab_size", 0),
    ],
)
def test_hybrid_rejects_invalid_configuration(
    hybrid_config,
    key,
    value,
):
    hybrid_config[key] = value

    with pytest.raises(ValueError):
        HybridArchitecture().validate_config(hybrid_config)


def test_hybrid_rejects_non_dictionary_configuration():
    with pytest.raises(ValueError):
        HybridArchitecture().validate_config(None)


def test_hybrid_runtime_mode_and_fusion_switching(hybrid_model):
    hybrid_model.set_mode("specialist")
    assert hybrid_model.mode == "specialist"

    hybrid_model.set_fusion_method("attention")
    assert hybrid_model.fusion_method == "attention"
    assert hybrid_model.fusion.method == "attention"

    hybrid_model.set_mode("collaborative")
    assert hybrid_model.mode == "collaborative"

    with pytest.raises(ValueError):
        hybrid_model.set_mode("invalid")

    with pytest.raises(ValueError):
        hybrid_model.set_fusion_method("invalid")
