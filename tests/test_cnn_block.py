import pytest
import torch

from core.architectures.cnn.block import CausalConvBlock


def test_output_shape():
    block = CausalConvBlock(32)
    output = block(torch.randn(2, 10, 32))
    assert output.shape == (2, 10, 32)


def test_sequence_length_preserved():
    block = CausalConvBlock(24, kernel_size=5)
    output = block(torch.randn(2, 17, 24))
    assert output.shape[1] == 17


def test_dilated_convolution():
    block = CausalConvBlock(32, kernel_size=3, dilation=2)
    output = block(torch.randn(2, 12, 32))
    assert output.shape == (2, 12, 32)


def test_causality():
    torch.manual_seed(42)
    block = CausalConvBlock(16, kernel_size=3, dropout=0.0)
    block.eval()

    original = torch.randn(1, 10, 16)
    modified = original.clone()

    # Change tokens from position 6 onward.
    modified[:, 6:, :] += 100.0

    original_output = block(original)
    modified_output = block(modified)

    # Earlier positions must remain unchanged.
    assert torch.allclose(
        original_output[:, :6, :],
        modified_output[:, :6, :],
        atol=1e-6,
    )


def test_residual_connection():
    block = CausalConvBlock(16)
    block.eval()

    inputs = torch.randn(2, 8, 16)
    output = block(inputs)

    assert not torch.equal(output, inputs)


def test_gradient_flow():
    block = CausalConvBlock(16)
    inputs = torch.randn(2, 8, 16, requires_grad=True)

    output = block(inputs)
    output.mean().backward()

    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()
    assert block.convolution.weight.grad is not None


@pytest.mark.parametrize("activation", ["relu", "gelu", "silu"])
def test_supported_activations(activation):
    block = CausalConvBlock(16, activation=activation)
    output = block(torch.randn(2, 8, 16))
    assert output.shape == (2, 8, 16)


@pytest.mark.parametrize("d_model", [0, -1, True])
def test_invalid_model_dimension(d_model):
    with pytest.raises(ValueError):
        CausalConvBlock(d_model)


@pytest.mark.parametrize("kernel_size", [0, -1, True])
def test_invalid_kernel_size(kernel_size):
    with pytest.raises(ValueError):
        CausalConvBlock(16, kernel_size=kernel_size)


@pytest.mark.parametrize("dilation", [0, -1, True])
def test_invalid_dilation(dilation):
    with pytest.raises(ValueError):
        CausalConvBlock(16, dilation=dilation)


@pytest.mark.parametrize("dropout", [-0.1, 1.0, True])
def test_invalid_dropout(dropout):
    with pytest.raises(ValueError):
        CausalConvBlock(16, dropout=dropout)


def test_invalid_activation():
    with pytest.raises(ValueError):
        CausalConvBlock(16, activation="invalid")


def test_invalid_input_rank():
    block = CausalConvBlock(16)

    with pytest.raises(ValueError):
        block(torch.randn(2, 16))


def test_invalid_hidden_dimension():
    block = CausalConvBlock(16)

    with pytest.raises(ValueError):
        block(torch.randn(2, 8, 32))


def test_empty_sequence():
    block = CausalConvBlock(16)

    with pytest.raises(ValueError):
        block(torch.randn(2, 0, 16))


def test_invalid_input_type():
    block = CausalConvBlock(16)

    with pytest.raises(TypeError):
        block([[1.0, 2.0]])


def test_single_token_sequence():
    block = CausalConvBlock(16, kernel_size=5)
    output = block(torch.randn(2, 1, 16))
    assert output.shape == (2, 1, 16)
