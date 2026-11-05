import pytest
import torch

from core.architectures.rwkv.channel_mixing import RWKVChannelMixing


@pytest.fixture
def module():
    torch.manual_seed(42)
    model = RWKVChannelMixing(d_model=32, dropout=0.0)
    model.eval()
    return model


def test_output_shape(module):
    x = torch.randn(2, 12, 32)
    output = module(x)

    assert output.shape == (2, 12, 32)
    assert torch.isfinite(output).all()


def test_causal_behavior(module):
    x = torch.randn(2, 10, 32)

    with torch.no_grad():
        full_output = module(x)
        prefix_output = module(x[:, :6, :])

    assert torch.allclose(
        full_output[:, :6, :],
        prefix_output,
        atol=1e-6,
        rtol=1e-5,
    )


def test_batch_independence(module):
    x = torch.randn(2, 8, 32)

    with torch.no_grad():
        batch_output = module(x)
        first_output = module(x[:1])
        second_output = module(x[1:])

    assert torch.allclose(batch_output[:1], first_output, atol=1e-6)
    assert torch.allclose(batch_output[1:], second_output, atol=1e-6)


def test_gradient_flow(module):
    x = torch.randn(2, 8, 32, requires_grad=True)

    output = module(x)
    loss = output.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0

    for parameter in module.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_numerical_stability(module):
    x = torch.randn(2, 8, 32) * 1000.0
    output = module(x)

    assert torch.isfinite(output).all()


def test_different_sequence_lengths(module):
    for length in (1, 2, 5, 16, 32):
        x = torch.randn(2, length, 32)
        output = module(x)

        assert output.shape == (2, length, 32)
        assert torch.isfinite(output).all()


def test_invalid_dimensions(module):
    with pytest.raises(ValueError):
        module(torch.randn(2, 32))

    with pytest.raises(ValueError):
        module(torch.randn(2, 8, 16))


def test_empty_sequence(module):
    with pytest.raises(ValueError):
        module(torch.randn(2, 0, 32))


def test_non_floating_input(module):
    with pytest.raises(TypeError):
        module(torch.ones(2, 8, 32, dtype=torch.long))


def test_non_finite_input(module):
    x = torch.randn(2, 8, 32)
    x[0, 0, 0] = float("inf")

    with pytest.raises(ValueError):
        module(x)


def test_invalid_configuration():
    with pytest.raises(ValueError):
        RWKVChannelMixing(d_model=0)

    with pytest.raises(ValueError):
        RWKVChannelMixing(d_model=32, expansion_factor=0)

    with pytest.raises(ValueError):
        RWKVChannelMixing(d_model=32, dropout=1.0)

    with pytest.raises(TypeError):
        RWKVChannelMixing(d_model=True)


def test_custom_expansion_factor():
    model = RWKVChannelMixing(
        d_model=32,
        expansion_factor=2,
    )

    assert model.d_ff == 64

    output = model(torch.randn(2, 5, 32))

    assert output.shape == (2, 5, 32)
