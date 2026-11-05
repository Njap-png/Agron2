import pytest
import torch

from core.architectures.mamba.selective_scan import (
    SelectiveStateSpace,
    selective_scan,
)


def test_selective_scan_output_shape():
    inputs = torch.randn(2, 5, 4)
    delta = torch.randn(2, 5, 4)
    A = -torch.ones(4, 3)
    B = torch.randn(2, 5, 3)
    C = torch.randn(2, 5, 3)
    D = torch.ones(4)

    output = selective_scan(inputs, delta, A, B, C, D)

    assert output.shape == inputs.shape
    assert torch.isfinite(output).all()


def test_selective_scan_matches_manual_recurrence():
    inputs = torch.tensor([[[1.0]]])
    delta = torch.tensor([[[0.0]]])
    A = torch.tensor([[-1.0]])
    B = torch.tensor([[[2.0]]])
    C = torch.tensor([[[3.0]]])
    D = torch.tensor([0.5])

    output = selective_scan(inputs, delta, A, B, C, D)

    dt = torch.nn.functional.softplus(delta.float())
    expected_state = (
        torch.exp(dt * A.view(1, 1, 1))
        * 0.0
        + dt * B * inputs.unsqueeze(-1)
    )
    expected = (
        (expected_state * C.unsqueeze(2)).sum(dim=-1)
        + inputs * D.view(1, 1, -1)
    )

    torch.testing.assert_close(output, expected)


def test_selective_scan_supports_multiple_sequence_positions():
    inputs = torch.randn(2, 8, 4)
    delta = torch.randn(2, 8, 4)
    A = -torch.ones(4, 3)
    B = torch.randn(2, 8, 3)
    C = torch.randn(2, 8, 3)
    D = torch.ones(4)

    output = selective_scan(inputs, delta, A, B, C, D)

    assert output.shape == (2, 8, 4)


def test_selective_scan_propagates_gradients():
    inputs = torch.randn(2, 5, 4, requires_grad=True)
    delta = torch.randn(2, 5, 4, requires_grad=True)
    A = (-torch.ones(4, 3)).requires_grad_()
    B = torch.randn(2, 5, 3, requires_grad=True)
    C = torch.randn(2, 5, 3, requires_grad=True)
    D = torch.ones(4, requires_grad=True)

    output = selective_scan(inputs, delta, A, B, C, D)
    output.square().mean().backward()

    for tensor in (inputs, delta, A, B, C, D):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_selective_scan_rejects_wrong_input_rank():
    with pytest.raises(ValueError, match="inputs must have shape"):
        selective_scan(
            torch.randn(2, 4),
            torch.randn(2, 4),
            -torch.ones(4, 3),
            torch.randn(2, 4, 3),
            torch.randn(2, 4, 3),
            torch.ones(4),
        )


def test_selective_scan_rejects_empty_sequence():
    with pytest.raises(ValueError, match="Sequence cannot be empty"):
        selective_scan(
            torch.empty(2, 0, 4),
            torch.empty(2, 0, 4),
            -torch.ones(4, 3),
            torch.empty(2, 0, 3),
            torch.empty(2, 0, 3),
            torch.ones(4),
        )


def test_selective_scan_rejects_mismatched_delta():
    with pytest.raises(ValueError, match="delta must have the same shape"):
        selective_scan(
            torch.randn(2, 5, 4),
            torch.randn(2, 5, 3),
            -torch.ones(4, 3),
            torch.randn(2, 5, 3),
            torch.randn(2, 5, 3),
            torch.ones(4),
        )


def test_selective_scan_rejects_invalid_state_dimensions():
    with pytest.raises(ValueError, match="A must have shape"):
        selective_scan(
            torch.randn(2, 5, 4),
            torch.randn(2, 5, 4),
            -torch.ones(3, 2),
            torch.randn(2, 5, 2),
            torch.randn(2, 5, 2),
            torch.ones(4),
        )


def test_selective_scan_rejects_mismatched_B():
    with pytest.raises(ValueError, match="B must have shape"):
        selective_scan(
            torch.randn(2, 5, 4),
            torch.randn(2, 5, 4),
            -torch.ones(4, 3),
            torch.randn(2, 5, 2),
            torch.randn(2, 5, 3),
            torch.ones(4),
        )


def test_selective_scan_rejects_mismatched_C():
    with pytest.raises(ValueError, match="C must have shape"):
        selective_scan(
            torch.randn(2, 5, 4),
            torch.randn(2, 5, 4),
            -torch.ones(4, 3),
            torch.randn(2, 5, 3),
            torch.randn(2, 5, 2),
            torch.ones(4),
        )


def test_selective_scan_rejects_mismatched_D():
    with pytest.raises(ValueError, match="D must have shape"):
        selective_scan(
            torch.randn(2, 5, 4),
            torch.randn(2, 5, 4),
            -torch.ones(4, 3),
            torch.randn(2, 5, 3),
            torch.randn(2, 5, 3),
            torch.ones(3),
        )


def test_selective_scan_rejects_integer_inputs():
    with pytest.raises(ValueError, match="floating-point"):
        selective_scan(
            torch.ones(2, 5, 4, dtype=torch.int64),
            torch.ones(2, 5, 4),
            -torch.ones(4, 3),
            torch.ones(2, 5, 3),
            torch.ones(2, 5, 3),
            torch.ones(4),
        )


def test_selective_state_space_initializes_stable_A():
    module = SelectiveStateSpace(
        inner_dimension=8,
        state_dimension=4,
        dt_rank=2,
    )

    A = -torch.exp(module.A_log)

    assert A.shape == (8, 4)
    assert torch.all(A < 0)


def test_selective_state_space_forward_shape_and_gradients():
    module = SelectiveStateSpace(
        inner_dimension=8,
        state_dimension=4,
        dt_rank=2,
    )

    inputs = torch.randn(2, 6, 8, requires_grad=True)
    output = module(inputs)

    assert output.shape == inputs.shape

    output.mean().backward()

    assert inputs.grad is not None
    assert module.A_log.grad is not None
    assert module.D.grad is not None


def test_selective_state_space_rejects_invalid_dimensions():
    with pytest.raises(ValueError, match="All dimensions must be positive"):
        SelectiveStateSpace(
            inner_dimension=0,
            state_dimension=4,
            dt_rank=2,
        )
