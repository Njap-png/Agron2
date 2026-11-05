import pytest
import torch

from core.architectures.moe.expert import MoEExpert


def test_expert_preserves_input_shape():
    expert = MoEExpert(d_model=32, expert_hidden_dim=64)

    inputs = torch.randn(2, 8, 32)
    outputs = expert(inputs)

    assert outputs.shape == inputs.shape


def test_expert_supports_two_dimensional_inputs():
    expert = MoEExpert(d_model=16, expert_hidden_dim=32)

    inputs = torch.randn(10, 16)
    outputs = expert(inputs)

    assert outputs.shape == (10, 16)


def test_expert_supports_custom_activation():
    expert = MoEExpert(
        d_model=16,
        expert_hidden_dim=32,
        activation="gelu",
    )

    outputs = expert(torch.randn(2, 4, 16))

    assert outputs.shape == (2, 4, 16)


def test_expert_propagates_gradients():
    expert = MoEExpert(d_model=16, expert_hidden_dim=32)

    inputs = torch.randn(2, 4, 16, requires_grad=True)
    outputs = expert(inputs)
    loss = outputs.square().mean()

    loss.backward()

    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()

    for parameter in expert.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize(
    "key,value",
    [
        ("d_model", 0),
        ("d_model", -1),
        ("d_model", True),
        ("expert_hidden_dim", 0),
        ("expert_hidden_dim", -1),
        ("expert_hidden_dim", True),
    ],
)
def test_expert_rejects_invalid_dimensions(key, value):
    config = {
        "d_model": 16,
        "expert_hidden_dim": 32,
    }
    config[key] = value

    with pytest.raises(ValueError):
        MoEExpert(**config)


@pytest.mark.parametrize("dropout", [-0.1, 1.0, 2.0, True, "0.2"])
def test_expert_rejects_invalid_dropout(dropout):
    with pytest.raises(ValueError, match="dropout"):
        MoEExpert(
            d_model=16,
            expert_hidden_dim=32,
            dropout=dropout,
        )


def test_expert_rejects_invalid_activation():
    with pytest.raises(ValueError, match="Unsupported activation"):
        MoEExpert(
            d_model=16,
            expert_hidden_dim=32,
            activation="invalid",
        )


def test_expert_rejects_wrong_input_dimension():
    expert = MoEExpert(d_model=16, expert_hidden_dim=32)

    with pytest.raises(ValueError, match="Expected final dimension"):
        expert(torch.randn(2, 4, 24))
