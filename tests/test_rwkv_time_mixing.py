import pytest
import torch

from core.architectures.rwkv.time_mixing import RWKVTimeMixing


@pytest.fixture
def module():
    torch.manual_seed(42)
    model = RWKVTimeMixing(
        d_model=32,
        dropout=0.0,
    )
    model.eval()
    return model


def test_output_shape(module):
    x = torch.randn(2, 12, 32)

    output = module(x)

    assert output.shape == (2, 12, 32)
    assert torch.isfinite(output).all()


def test_causal_behavior(module):
    """
    Adding future tokens must not change earlier outputs.
    """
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
    """
    Processing sequences together must match processing them separately.
    """
    x = torch.randn(2, 8, 32)

    with torch.no_grad():
        batch_output = module(x)
        first_output = module(x[:1])
        second_output = module(x[1:])

    assert torch.allclose(
        batch_output[:1],
        first_output,
        atol=1e-6,
    )

    assert torch.allclose(
        batch_output[1:],
        second_output,
        atol=1e-6,
    )


def test_gradient_flow(module):
    x = torch.randn(
        2,
        8,
        32,
        requires_grad=True,
    )

    output = module(x)
    loss = output.square().mean()

    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0

    parameters_with_gradients = 0

    for parameter in module.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()

        if parameter.grad.abs().sum() > 0:
            parameters_with_gradients += 1

    assert parameters_with_gradients > 0


def test_numerical_stability(module):
    """
    Large inputs should not produce NaN or infinite outputs.
    """
    x = torch.randn(2, 12, 32) * 1000.0

    output = module(x)

    assert torch.isfinite(output).all()


def test_different_sequence_lengths(module):
    for sequence_length in (1, 2, 5, 16, 32):
        x = torch.randn(2, sequence_length, 32)

        output = module(x)

        assert output.shape == (2, sequence_length, 32)
        assert torch.isfinite(output).all()


def test_invalid_dimensions_are_rejected(module):
    with pytest.raises(ValueError):
        module(torch.randn(2, 32))

    with pytest.raises(ValueError):
        module(torch.randn(2, 8, 16))


def test_empty_sequence_is_rejected(module):
    with pytest.raises(ValueError):
        module(torch.randn(2, 0, 32))


def test_non_floating_input_is_rejected(module):
    with pytest.raises(TypeError):
        module(torch.ones(2, 8, 32, dtype=torch.long))


def test_non_finite_input_is_rejected(module):
    x = torch.randn(2, 8, 32)
    x[0, 0, 0] = float("nan")

    with pytest.raises(ValueError):
        module(x)


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        RWKVTimeMixing(d_model=0)

    with pytest.raises(ValueError):
        RWKVTimeMixing(d_model=32, dropout=1.0)

    with pytest.raises(ValueError):
        RWKVTimeMixing(d_model=32, initial_decay=1.0)

    with pytest.raises(TypeError):
        RWKVTimeMixing(d_model=True)
