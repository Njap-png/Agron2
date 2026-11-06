import pytest
import torch

from core.architectures.s4.block import S4Block


@pytest.fixture
def block():
    return S4Block(
        d_model=16,
        state_dimension=8,
        expansion_factor=2,
        dropout=0.0,
    )


def test_block_initialization(block):
    assert block.d_model == 16
    assert block.inner_dimension == 32


def test_forward_output_shape(block):
    inputs = torch.randn(2, 12, 16)

    output = block(inputs)

    assert output.shape == inputs.shape


def test_forward_output_is_finite(block):
    inputs = torch.randn(2, 12, 16)

    output = block(inputs)

    assert torch.isfinite(output).all()


def test_block_preserves_input_dtype(block):
    block = block.double()

    inputs = torch.randn(2, 8, 16, dtype=torch.float64)

    output = block(inputs)

    assert output.dtype == inputs.dtype
    assert output.shape == inputs.shape


def test_block_is_causal(block):
    block.eval()

    inputs = torch.randn(1, 12, 16)
    modified = inputs.clone()
    modified[:, 8:, :] += 100.0

    original_output = block(inputs)
    modified_output = block(modified)

    torch.testing.assert_close(
        original_output[:, :8, :],
        modified_output[:, :8, :],
        rtol=1e-5,
        atol=1e-6,
    )


def test_all_parameters_receive_finite_gradients(block):
    inputs = torch.randn(2, 8, 16)

    output = block(inputs)
    output.square().mean().backward()

    for name, parameter in block.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_input_gradient_flow(block):
    inputs = torch.randn(
        2, 8, 16, requires_grad=True
    )

    output = block(inputs)
    output.square().mean().backward()

    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()
    assert torch.count_nonzero(inputs.grad) > 0


def test_dropout_configuration():
    block = S4Block(
        d_model=16,
        state_dimension=8,
        expansion_factor=2,
        dropout=0.25,
    )

    assert block.dropout.p == 0.25


@pytest.mark.parametrize(
    "d_model, state_dimension, expansion_factor, dropout",
    [
        (0, 8, 2, 0.0),
        (-1, 8, 2, 0.0),
        (16, 0, 2, 0.0),
        (16, -1, 2, 0.0),
        (16, 8, 0, 0.0),
        (16, 8, -1, 0.0),
        (16, 8, 2, -0.1),
        (16, 8, 2, 1.0),
    ],
)
def test_invalid_configuration_is_rejected(
    d_model, state_dimension, expansion_factor, dropout
):
    with pytest.raises(ValueError):
        S4Block(
            d_model=d_model,
            state_dimension=state_dimension,
            expansion_factor=expansion_factor,
            dropout=dropout,
        )


@pytest.mark.parametrize(
    "shape",
    [
        (8, 16),
        (2, 8),
        (1, 2, 3, 4),
    ],
)
def test_invalid_input_rank_is_rejected(block, shape):
    inputs = torch.randn(*shape)

    with pytest.raises(ValueError, match="shape"):
        block(inputs)


def test_empty_sequence_is_rejected(block):
    inputs = torch.randn(2, 0, 16)

    with pytest.raises(ValueError, match="empty"):
        block(inputs)


def test_wrong_feature_dimension_is_rejected(block):
    inputs = torch.randn(2, 8, 12)

    with pytest.raises(ValueError, match="Expected dimension"):
        block(inputs)
