import pytest
import torch

from core.architectures.s4.state_space import DiagonalStateSpace


@pytest.fixture
def state_space():
    return DiagonalStateSpace(
        d_model=16,
        state_dimension=8,
    )


def test_initialization_creates_expected_parameters(state_space):
    assert state_space.A_log.shape == (16, 8)
    assert state_space.B.shape == (16, 8)
    assert state_space.C.shape == (16, 8)
    assert state_space.D.shape == (16,)
    assert state_space.log_step.shape == (16,)


def test_forward_output_shape(state_space):
    inputs = torch.randn(2, 12, 16)

    output = state_space(inputs)

    assert output.shape == (2, 12, 16)


def test_forward_output_is_finite(state_space):
    inputs = torch.randn(2, 12, 16)

    output = state_space(inputs)

    assert torch.isfinite(output).all()


def test_discrete_parameters_are_stable(state_space):
    A_bar, B_bar = state_space.discrete_parameters()

    assert A_bar.shape == (16, 8)
    assert B_bar.shape == (16, 8)

    assert torch.isfinite(A_bar).all()
    assert torch.isfinite(B_bar).all()

    assert torch.all(A_bar > 0)
    assert torch.all(A_bar < 1)


def test_forward_preserves_input_dtype(state_space):
    inputs = torch.randn(2, 8, 16, dtype=torch.float64)

    output = state_space(inputs)

    assert output.dtype == inputs.dtype
    assert output.shape == inputs.shape


def test_forward_is_causal(state_space):
    state_space.eval()

    inputs = torch.randn(1, 10, 16)
    modified = inputs.clone()

    modified[:, 7:, :] += 100.0

    original_output = state_space(inputs)
    modified_output = state_space(modified)

    torch.testing.assert_close(
        original_output[:, :7, :],
        modified_output[:, :7, :],
        rtol=0,
        atol=0,
    )


def test_all_parameters_receive_finite_gradients(state_space):
    inputs = torch.randn(2, 8, 16)

    output = state_space(inputs)
    loss = output.square().mean()
    loss.backward()

    for name, parameter in state_space.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_input_gradient_flow(state_space):
    inputs = torch.randn(
        2, 8, 16, requires_grad=True
    )

    output = state_space(inputs)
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
    with pytest.raises(ValueError):
        DiagonalStateSpace(
            d_model=d_model,
            state_dimension=state_dimension,
        )


@pytest.mark.parametrize(
    "shape",
    [
        (8, 16),
        (2, 8),
        (1, 2, 3, 4),
    ],
)
def test_invalid_input_rank_is_rejected(state_space, shape):
    inputs = torch.randn(*shape)

    with pytest.raises(ValueError, match="shape"):
        state_space(inputs)


def test_empty_sequence_is_rejected(state_space):
    inputs = torch.randn(2, 0, 16)

    with pytest.raises(ValueError, match="empty"):
        state_space(inputs)


def test_wrong_feature_dimension_is_rejected(state_space):
    inputs = torch.randn(2, 8, 12)

    with pytest.raises(ValueError, match="Expected dimension"):
        state_space(inputs)
