import pytest
import torch

from core.architectures.hyena.block import HyenaBlock


def test_block_output_shape():
    block = HyenaBlock(d_model=32, max_length=64)

    inputs = torch.randn(2, 16, 32)
    output = block(inputs)

    assert output.shape == inputs.shape
    assert torch.isfinite(output).all()


def test_block_supports_variable_sequence_lengths():
    block = HyenaBlock(d_model=32, max_length=64)

    for length in (1, 8, 16, 32, 64):
        inputs = torch.randn(2, length, 32)
        output = block(inputs)

        assert output.shape == inputs.shape


def test_block_preserves_residual_gradient_flow():
    block = HyenaBlock(d_model=16, max_length=16)

    inputs = torch.randn(
        2, 8, 16,
        requires_grad=True,
    )

    output = block(inputs)
    output.sum().backward()

    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()
    assert inputs.grad.abs().sum().item() > 0


def test_block_rejects_wrong_input_dimensions():
    block = HyenaBlock(d_model=16, max_length=16)

    with pytest.raises(ValueError):
        block(torch.randn(2, 8))


def test_block_rejects_wrong_channel_dimension():
    block = HyenaBlock(d_model=16, max_length=16)

    with pytest.raises(ValueError):
        block(torch.randn(2, 8, 32))


def test_block_rejects_excessive_sequence_length():
    block = HyenaBlock(d_model=16, max_length=8)

    with pytest.raises(ValueError):
        block(torch.randn(2, 9, 16))


def test_block_rejects_invalid_d_model():
    with pytest.raises(ValueError):
        HyenaBlock(d_model=0, max_length=16)


def test_block_rejects_invalid_feed_forward_dimension():
    with pytest.raises(ValueError):
        HyenaBlock(d_model=16, max_length=16, d_ff=0)
