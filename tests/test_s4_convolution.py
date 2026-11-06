import pytest
import torch

from core.architectures.s4.convolution import S4Convolution


@pytest.fixture
def convolution():
    return S4Convolution(
        d_model=16,
        state_dimension=8,
    )


def test_kernel_has_expected_shape(convolution):
    kernel = convolution.generate_kernel(12)

    assert kernel.shape == (16, 12)


def test_kernel_contains_finite_values(convolution):
    kernel = convolution.generate_kernel(12)

    assert torch.isfinite(kernel).all()


def test_forward_output_shape(convolution):
    inputs = torch.randn(2, 12, 16)

    output = convolution(inputs)

    assert output.shape == inputs.shape


def test_forward_output_is_finite(convolution):
    inputs = torch.randn(2, 12, 16)

    output = convolution(inputs)

    assert torch.isfinite(output).all()


def test_fft_matches_recurrent_state_space(convolution):
    inputs = torch.randn(2, 12, 16)

    fft_output = convolution(inputs)
    recurrent_output = convolution.state_space(inputs)

    torch.testing.assert_close(
        fft_output,
        recurrent_output,
        rtol=1e-5,
        atol=1e-6,
    )


def test_forward_is_causal(convolution):
    inputs = torch.randn(1, 12, 16)
    modified = inputs.clone()

    modified[:, 8:, :] += 100.0

    original_output = convolution(inputs)
    modified_output = convolution(modified)

    torch.testing.assert_close(
        original_output[:, :8, :],
        modified_output[:, :8, :],
        rtol=1e-5,
        atol=1e-6,
    )


def test_all_parameters_receive_finite_gradients(convolution):
    inputs = torch.randn(2, 8, 16)

    output = convolution(inputs)
    output.square().mean().backward()

    for name, parameter in convolution.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_input_gradient_flow(convolution):
    inputs = torch.randn(
        2, 8, 16, requires_grad=True
    )

    output = convolution(inputs)
    output.square().mean().backward()

    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()
    assert torch.count_nonzero(inputs.grad) > 0


@pytest.mark.parametrize(
    "d_model, state_dimension",
    [
        (0, 8),
        (-1, 8),
        (16, 0),
        (16, -1),
    ],
)
def test_invalid_dimensions_are_rejected(
    d_model, state_dimension
):
    with pytest.raises(ValueError, match="positive"):
        S4Convolution(
            d_model=d_model,
            state_dimension=state_dimension,
        )


@pytest.mark.parametrize(
    "sequence_length",
    [0, -1, 1.5, True, None, "8"],
)
def test_invalid_kernel_lengths_are_rejected(
    convolution, sequence_length
):
    with pytest.raises(ValueError, match="positive integer"):
        convolution.generate_kernel(sequence_length)


@pytest.mark.parametrize(
    "shape",
    [
        (8, 16),
        (2, 8),
        (1, 2, 3, 4),
    ],
)
def test_invalid_input_rank_is_rejected(convolution, shape):
    inputs = torch.randn(*shape)

    with pytest.raises(ValueError, match="shape"):
        convolution(inputs)


def test_empty_sequence_is_rejected(convolution):
    inputs = torch.randn(2, 0, 16)

    with pytest.raises(ValueError, match="empty"):
        convolution(inputs)


def test_wrong_feature_dimension_is_rejected(convolution):
    inputs = torch.randn(2, 8, 12)

    with pytest.raises(ValueError, match="Expected dimension"):
        convolution(inputs)

@pytest.mark.parametrize(
    "batch_size, sequence_length",
    [
        (1, 1),
        (1, 2),
        (2, 3),
        (3, 7),
        (1, 16),
        (2, 31),
    ],
)
def test_fft_matches_recurrent_across_sequence_lengths(
    convolution,
    batch_size,
    sequence_length,
):
    inputs = torch.randn(
        batch_size,
        sequence_length,
        convolution.d_model,
    )

    fft_output = convolution(inputs)
    recurrent_output = convolution.state_space(inputs)

    torch.testing.assert_close(
        fft_output,
        recurrent_output,
        rtol=1e-5,
        atol=1e-6,
    )

def test_fft_and_recurrent_gradients_match(convolution):
    inputs = torch.randn(
        2,
        11,
        convolution.d_model,
        requires_grad=True,
    )

    fft_output = convolution(inputs)
    recurrent_output = convolution.state_space(inputs)

    fft_loss = fft_output.square().mean()
    recurrent_loss = recurrent_output.square().mean()

    parameters = [
        inputs,
        *convolution.state_space.parameters(),
    ]

    fft_gradients = torch.autograd.grad(
        fft_loss,
        parameters,
    )

    recurrent_gradients = torch.autograd.grad(
        recurrent_loss,
        parameters,
    )

    for index, (fft_gradient, recurrent_gradient) in enumerate(
        zip(fft_gradients, recurrent_gradients)
    ):
        assert torch.isfinite(fft_gradient).all(), index
        assert torch.isfinite(recurrent_gradient).all(), index

        torch.testing.assert_close(
            fft_gradient,
            recurrent_gradient,
            rtol=1e-4,
            atol=1e-6,
        )

@pytest.mark.parametrize(
    "sequence_length, split_position",
    [
        (7, 1),
        (12, 5),
        (17, 9),
        (32, 16),
    ],
)
def test_fft_causality_across_sequence_lengths(
    convolution,
    sequence_length,
    split_position,
):
    inputs = torch.randn(
        2,
        sequence_length,
        convolution.d_model,
    )

    modified = inputs.clone()
    modified[:, split_position:, :] += 100.0

    original_output = convolution(inputs)
    modified_output = convolution(modified)

    torch.testing.assert_close(
        original_output[:, :split_position, :],
        modified_output[:, :split_position, :],
        rtol=0,
        atol=1e-6,
    )

@pytest.mark.parametrize(
    "input_scale",
    [1e-6, 1.0, 1e3],
)
def test_fft_and_recurrent_remain_finite_at_different_scales(
    convolution,
    input_scale,
):
    inputs = (
        torch.randn(2, 19, convolution.d_model)
        * input_scale
    )

    fft_output = convolution(inputs)
    recurrent_output = convolution.state_space(inputs)

    assert torch.isfinite(fft_output).all()
    assert torch.isfinite(recurrent_output).all()

    torch.testing.assert_close(
        fft_output,
        recurrent_output,
        rtol=1e-4,
        atol=1e-6,
    )

@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16],
)
def test_mixed_precision_matches_recurrent_and_preserves_gradients(
    convolution,
    dtype,
):
    recurrent = convolution.state_space

    inputs = torch.randn(
        2,
        17,
        convolution.d_model,
        dtype=dtype,
        requires_grad=True,
    )

    fft_output = convolution(inputs)
    recurrent_output = recurrent(inputs)

    assert fft_output.dtype == dtype
    assert recurrent_output.dtype == dtype

    assert torch.isfinite(fft_output).all()
    assert torch.isfinite(recurrent_output).all()

    torch.testing.assert_close(
        fft_output.float(),
        recurrent_output.float(),
        rtol=2e-2,
        atol=2e-3,
    )

    fft_output.float().square().mean().backward()

    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()

def test_single_position_sequence_has_finite_gradients(convolution):
    inputs = torch.randn(
        2,
        1,
        convolution.d_model,
        requires_grad=True,
    )

    output = convolution(inputs)

    assert output.shape == inputs.shape
    assert torch.isfinite(output).all()

    output.square().mean().backward()

    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()

    for name, parameter in convolution.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
