import pytest
import torch

from core.architectures.moe.model import AgronMoE


@pytest.fixture
def model():
    return AgronMoE(
        vocab_size=128,
        d_model=32,
        num_experts=4,
        top_k=2,
        expert_hidden_dim=64,
        dropout=0.0,
    )


@pytest.fixture
def token_ids():
    return torch.randint(0, 128, (2, 8))


def test_model_initializes(model):
    assert isinstance(model, AgronMoE)


def test_model_implements_sequence_encoder_interface(model):
    from core.interfaces import SequenceEncoderInterface

    assert isinstance(model, SequenceEncoderInterface)


def test_output_dimension(model):
    assert model.output_dimension == 32


def test_forward_output_shape(model, token_ids):
    output = model(token_ids)

    assert output.shape == (2, 8, 32)


def test_encode_output_shape(model, token_ids):
    output = model.encode(token_ids)

    assert output.shape == (2, 8, 32)


def test_forward_returns_finite_values(model, token_ids):
    output = model(token_ids)

    assert torch.isfinite(output).all()


def test_forward_with_auxiliary_returns_expected_keys(model, token_ids):
    result = model.forward_with_auxiliary(token_ids)

    expected_keys = {
        "hidden_states",
        "auxiliary_loss",
        "router_logits",
        "router_probabilities",
        "expert_indices",
        "routing_weights",
        "statistics",
    }

    assert set(result.keys()) == expected_keys


def test_auxiliary_loss_is_finite(model, token_ids):
    result = model.forward_with_auxiliary(token_ids)

    assert result["auxiliary_loss"].ndim == 0
    assert torch.isfinite(result["auxiliary_loss"])


def test_router_output_shapes(model, token_ids):
    result = model.forward_with_auxiliary(token_ids)

    assert result["router_logits"].shape == (2, 8, 4)
    assert result["router_probabilities"].shape == (2, 8, 4)
    assert result["expert_indices"].shape == (2, 8, 2)
    assert result["routing_weights"].shape == (2, 8, 2)


def test_router_probabilities_sum_to_one(model, token_ids):
    result = model.forward_with_auxiliary(token_ids)

    sums = result["router_probabilities"].sum(dim=-1)

    assert torch.allclose(
        sums,
        torch.ones_like(sums),
        atol=1e-6,
    )


def test_selected_experts_are_unique_per_token(model, token_ids):
    result = model.forward_with_auxiliary(token_ids)

    indices = result["expert_indices"]

    for token_indices in indices.reshape(-1, model.top_k):
        assert torch.unique(token_indices).numel() == model.top_k


def test_expert_statistics_are_returned(model, token_ids):
    result = model.forward_with_auxiliary(token_ids)

    statistics = result["statistics"]

    assert statistics["assignment_counts"].shape == (4,)
    assert statistics["assignment_fraction"].shape == (4,)
    assert statistics["mean_probability"].shape == (4,)
    assert statistics["utilization_entropy"].ndim == 0


def test_sparse_dispatch_processes_only_selected_assignments(model, token_ids):
    processed_tokens = [0 for _ in range(model.num_experts)]
    handles = []

    for index, expert in enumerate(model.experts):
        def record_input(module, inputs, expert_index=index):
            processed_tokens[expert_index] += inputs[0].shape[0]

        handles.append(expert.register_forward_pre_hook(record_input))

    try:
        result = model.forward_with_auxiliary(token_ids)
    finally:
        for handle in handles:
            handle.remove()

    expected_counts = (
        result["statistics"]["assignment_counts"].tolist()
    )

    assert processed_tokens == expected_counts
    assert sum(processed_tokens) == (
        token_ids.numel() * model.top_k
    )


def test_expert_parameters_receive_gradients(model, token_ids):
    output = model(token_ids)

    loss = output.square().mean()
    loss.backward()

    for expert in model.experts:
        gradients = [
            parameter.grad
            for parameter in expert.parameters()
            if parameter.requires_grad
        ]

        assert any(
            gradient is not None
            and torch.isfinite(gradient).all()
            and gradient.abs().sum() > 0
            for gradient in gradients
        )


def test_router_receives_gradients_with_top_two_routing(model, token_ids):
    result = model.forward_with_auxiliary(token_ids)

    loss = (
        result["hidden_states"].square().mean()
        + result["auxiliary_loss"]
    )

    loss.backward()

    gradient = model.router.gate.weight.grad

    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0


def test_router_receives_gradients_with_top_one_routing():
    model = AgronMoE(
        vocab_size=128,
        d_model=32,
        num_experts=4,
        top_k=1,
        dropout=0.0,
    )

    token_ids = torch.randint(0, 128, (2, 8))

    result = model.forward_with_auxiliary(token_ids)

    loss = (
        result["hidden_states"].square().mean()
        + result["auxiliary_loss"]
    )

    loss.backward()

    gradient = model.router.gate.weight.grad

    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0


def test_embedding_receives_gradients(model, token_ids):
    output = model(token_ids)

    output.square().mean().backward()

    gradient = model.embedding.weight.grad

    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0


@pytest.mark.parametrize(
    "invalid_ids",
    [
        torch.tensor([1, 2, 3]),
        torch.empty((0, 4), dtype=torch.long),
        torch.empty((2, 0), dtype=torch.long),
        torch.ones((2, 4), dtype=torch.float32),
        torch.tensor([[1, 2, 128]]),
        torch.tensor([[-1, 2, 3]]),
    ],
)
def test_invalid_token_ids_are_rejected(model, invalid_ids):
    with pytest.raises((TypeError, ValueError)):
        model(invalid_ids)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vocab_size": 0, "d_model": 32},
        {"vocab_size": 128, "d_model": 0},
        {"vocab_size": 128, "d_model": 32, "num_experts": 0},
        {"vocab_size": 128, "d_model": 32, "top_k": 0},
        {
            "vocab_size": 128,
            "d_model": 32,
            "num_experts": 4,
            "top_k": 5,
        },
        {
            "vocab_size": 128,
            "d_model": 32,
            "expert_hidden_dim": 0,
        },
        {"vocab_size": 128, "d_model": 32, "dropout": 1.0},
        {"vocab_size": 128, "d_model": 32, "padding_idx": 128},
    ],
)
def test_invalid_model_configuration_is_rejected(kwargs):
    with pytest.raises((TypeError, ValueError)):
        AgronMoE(**kwargs)


def test_single_expert_configuration():
    model = AgronMoE(
        vocab_size=32,
        d_model=16,
        num_experts=1,
        top_k=1,
        dropout=0.0,
    )

    output = model(torch.randint(0, 32, (2, 4)))

    assert output.shape == (2, 4, 16)


def test_top_k_equal_to_expert_count():
    model = AgronMoE(
        vocab_size=32,
        d_model=16,
        num_experts=3,
        top_k=3,
        dropout=0.0,
    )

    result = model.forward_with_auxiliary(
        torch.randint(0, 32, (2, 4))
    )

    assert result["expert_indices"].shape == (2, 4, 3)
