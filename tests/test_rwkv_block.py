import pytest
import torch

from core.architectures.rwkv.block import RWKVBlock


@pytest.fixture
def block():
    torch.manual_seed(42)
    model = RWKVBlock(
        d_model=32,
        expansion_factor=2,
        dropout=0.0,
    )
    model.eval()
    return model


def test_output_shape(block):
    x = torch.randn(2, 12, 32)
    output = block(x)

    assert output.shape == (2, 12, 32)
    assert torch.isfinite(output).all()


def test_residual_connections(block):
    x = torch.randn(2, 8, 32)

    with torch.no_grad():
        output = block(x)

    assert output.shape == x.shape
    assert not torch.allclose(output, torch.zeros_like(output))


def test_causal_behavior(block):
    x = torch.randn(2, 10, 32)

    with torch.no_grad():
        full_output = block(x)
        prefix_output = block(x[:, :6, :])

    assert torch.allclose(
        full_output[:, :6, :],
        prefix_output,
        atol=1e-5,
        rtol=1e-5,
    )


def test_batch_independence(block):
    x = torch.randn(2, 8, 32)

    with torch.no_grad():
        batch_output = block(x)
        first_output = block(x[:1])
        second_output = block(x[1:])

    assert torch.allclose(batch_output[:1], first_output, atol=1e-5)
    assert torch.allclose(batch_output[1:], second_output, atol=1e-5)


def test_gradient_flow(block):
    x = torch.randn(2, 8, 32, requires_grad=True)

    output = block(x)
    loss = output.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0

    for parameter in block.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_numerical_stability(block):
    x = torch.randn(2, 8, 32) * 1000.0
    output = block(x)

    assert torch.isfinite(output).all()


def test_single_token_sequence(block):
    x = torch.randn(2, 1, 32)
    output = block(x)

    assert output.shape == (2, 1, 32)
    assert torch.isfinite(output).all()


def test_invalid_dimensions(block):
    with pytest.raises(ValueError):
        block(torch.randn(2, 32))

    with pytest.raises(ValueError):
        block(torch.randn(2, 8, 16))


def test_invalid_model_dimension():
    with pytest.raises(ValueError):
        RWKVBlock(d_model=0)


def test_invalid_normalization_epsilon():
    with pytest.raises(ValueError):
        RWKVBlock(d_model=32, norm_eps=0.0)


def test_custom_expansion_factor():
    model = RWKVBlock(
        d_model=32,
        expansion_factor=2,
    )

    assert model.channel_mixing.d_ff == 64
