import pytest
import torch

from core.architectures.hyena.operator import HyenaOperator


def test_operator_output_shape():
    operator = HyenaOperator(
        d_model=32,
        max_length=64,
    )

    inputs = torch.randn(2, 16, 32)
    output = operator(inputs)

    assert output.shape == (2, 16, 32)
    assert torch.isfinite(output).all()


def test_causal_convolution_matches_direct_calculation():
    inputs = torch.tensor(
        [[[1.0], [2.0], [3.0], [4.0]]]
    )

    kernel = torch.tensor(
        [[1.0], [2.0], [3.0], [4.0]]
    )

    output = HyenaOperator.causal_convolution(
        inputs,
        kernel,
    )

    expected = torch.tensor(
        [[[1.0], [4.0], [10.0], [20.0]]]
    )

    assert torch.allclose(output, expected, atol=1e-5)


def test_causal_convolution_does_not_use_future_inputs():
    torch.manual_seed(42)

    inputs = torch.randn(1, 8, 4)
    kernel = torch.randn(8, 4)

    original = HyenaOperator.causal_convolution(
        inputs,
        kernel,
    )

    modified_inputs = inputs.clone()
    modified_inputs[:, 5:, :] += 1000.0

    modified = HyenaOperator.causal_convolution(
        modified_inputs,
        kernel,
    )

    assert torch.allclose(
        original[:, :5, :],
        modified[:, :5, :],
        atol=1e-3,
    )


def test_operator_does_not_use_future_tokens():
    torch.manual_seed(123)

    operator = HyenaOperator(
        d_model=16,
        max_length=16,
    )
    operator.eval()

    inputs = torch.randn(1, 8, 16)

    original = operator(inputs)

    modified_inputs = inputs.clone()
    modified_inputs[:, 5:, :] += 100.0

    modified = operator(modified_inputs)

    assert torch.allclose(
        original[:, :5, :],
        modified[:, :5, :],
        atol=1e-5,
    )


def test_operator_gradient_flow():
    operator = HyenaOperator(
        d_model=16,
        max_length=16,
    )

    inputs = torch.randn(
        2, 8, 16,
        requires_grad=True,
    )

    output = operator(inputs)
    loss = output.square().mean()
    loss.backward()

    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()

    filter_gradients = [
        parameter.grad
        for parameter in operator.filter_generator.parameters()
        if parameter.grad is not None
    ]

    assert filter_gradients
    assert any(
        gradient.abs().sum().item() > 0
        for gradient in filter_gradients
    )


def test_operator_rejects_wrong_dimensions():
    operator = HyenaOperator(
        d_model=16,
        max_length=16,
    )

    with pytest.raises(ValueError):
        operator(torch.randn(2, 8))


def test_operator_rejects_wrong_channel_dimension():
    operator = HyenaOperator(
        d_model=16,
        max_length=16,
    )

    with pytest.raises(ValueError):
        operator(torch.randn(2, 8, 32))


def test_operator_rejects_excessive_sequence_length():
    operator = HyenaOperator(
        d_model=16,
        max_length=8,
    )

    with pytest.raises(ValueError):
        operator(torch.randn(2, 9, 16))


def test_operator_rejects_empty_sequence():
    operator = HyenaOperator(
        d_model=16,
        max_length=8,
    )

    with pytest.raises(ValueError):
        operator(torch.randn(2, 0, 16))
