import pytest
import torch

from core.architectures.retnet.block import RetNetBlock


def create_block(normalization="rmsnorm"):
    return RetNetBlock(
        d_model=32,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        normalization=normalization,
    )


def test_retnet_block_output_shape():
    model = create_block()
    output = model(torch.randn(2, 8, 32))

    assert output.shape == (2, 8, 32)


def test_retnet_block_output_is_finite():
    model = create_block()
    output = model(torch.randn(2, 8, 32))

    assert torch.isfinite(output).all()


def test_retnet_block_supports_rmsnorm():
    model = create_block("rmsnorm")

    assert model(torch.randn(2, 8, 32)).shape == (2, 8, 32)


def test_retnet_block_supports_layernorm():
    model = create_block("layernorm")

    assert model(torch.randn(2, 8, 32)).shape == (2, 8, 32)


def test_retnet_block_supports_gradient_flow():
    model = create_block()

    x = torch.randn(2, 8, 32, requires_grad=True)
    output = model(x)

    loss = output.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, (
            f"Missing gradient for {name}"
        )
        assert torch.isfinite(parameter.grad).all(), (
            f"Non-finite gradient for {name}"
        )


def test_retnet_block_rejects_invalid_dimensions():
    with pytest.raises(ValueError, match="divisible"):
        RetNetBlock(
            d_model=30,
            n_heads=4,
            d_ff=64,
        )


def test_retnet_block_rejects_wrong_input_rank():
    model = create_block()

    with pytest.raises(ValueError, match="shape"):
        model(torch.randn(2, 32))


def test_retnet_block_rejects_empty_sequence():
    model = create_block()

    with pytest.raises(ValueError, match="cannot be empty"):
        model(torch.randn(2, 0, 32))
