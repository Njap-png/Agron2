import pytest
import torch

from core.architectures.mamba.block import MambaBlock


def create_block():
    return MambaBlock(
        d_model=16,
        state_dimension=4,
        expansion_factor=2,
        convolution_kernel=4,
        dt_rank=2,
        dropout=0.0,
    )


def test_block_output_shape():
    module = create_block()
    inputs = torch.randn(2, 8, 16)

    output = module(inputs)

    assert output.shape == inputs.shape


def test_block_preserves_single_token_sequence():
    module = create_block()
    inputs = torch.randn(2, 1, 16)

    output = module(inputs)

    assert output.shape == inputs.shape
    assert torch.isfinite(output).all()


def test_block_handles_short_sequences():
    module = create_block()
    inputs = torch.randn(2, 2, 16)

    output = module(inputs)

    assert output.shape == inputs.shape


def test_block_handles_sequences_longer_than_kernel():
    module = create_block()
    inputs = torch.randn(2, 12, 16)

    output = module(inputs)

    assert output.shape == inputs.shape


def test_block_propagates_gradients():
    module = create_block()
    inputs = torch.randn(2, 6, 16, requires_grad=True)

    output = module(inputs)
    output.square().mean().backward()

    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()

    for parameter in module.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_block_causal_convolution():
    torch.manual_seed(42)

    module = create_block()
    module.eval()

    first = torch.randn(1, 8, 16)
    second = first.clone()
    second[:, 5:, :] = torch.randn_like(second[:, 5:, :]) * 10

    with torch.no_grad():
        output_first = module(first)
        output_second = module(second)

    torch.testing.assert_close(
        output_first[:, :5, :],
        output_second[:, :5, :],
    )


def test_block_rejects_wrong_input_rank():
    module = create_block()

    with pytest.raises(ValueError, match="inputs must have shape"):
        module(torch.randn(2, 16))


def test_block_rejects_wrong_model_dimension():
    module = create_block()

    with pytest.raises(ValueError, match="Expected hidden dimension"):
        module(torch.randn(2, 5, 12))


def test_block_rejects_empty_sequence():
    module = create_block()

    with pytest.raises(ValueError, match="Sequence cannot be empty"):
        module(torch.empty(2, 0, 16))


def test_block_rejects_invalid_dropout():
    with pytest.raises(ValueError, match=r"dropout must be in"):
        MambaBlock(
            d_model=16,
            state_dimension=4,
            expansion_factor=2,
            convolution_kernel=4,
            dt_rank=2,
            dropout=1.0,
        )


def test_block_rejects_invalid_expansion_factor():
    with pytest.raises(ValueError, match="expansion_factor must be positive"):
        MambaBlock(
            d_model=16,
            expansion_factor=0,
        )


def test_block_rejects_invalid_convolution_kernel():
    with pytest.raises(ValueError, match="convolution_kernel must be positive"):
        MambaBlock(
            d_model=16,
            convolution_kernel=0,
        )
