import pytest
import torch

from core.architectures.diffusion.blocks import (
    TimeConditionedResidualBlock,
)


@pytest.mark.parametrize(
    "in_channels,out_channels,batch,length",
    [
        (32, 32, 2, 16),
        (32, 64, 4, 32),
        (64, 32, 2, 64),
        (16, 16, 1, 8),
        (2, 2, 1, 1),
    ],
)
def test_block_output_shape(in_channels, out_channels, batch, length):
    block = TimeConditionedResidualBlock(
        in_channels,
        out_channels,
        time_embedding_dim=64,
    )

    features = torch.randn(batch, in_channels, length)
    time_embedding = torch.randn(batch, 64)

    output = block(features, time_embedding)

    assert output.shape == (batch, out_channels, length)
    assert torch.isfinite(output).all()


def test_input_and_timestep_gradients():
    block = TimeConditionedResidualBlock(32, 64, 128)

    features = torch.randn(2, 32, 24, requires_grad=True)
    time_embedding = torch.randn(2, 128, requires_grad=True)

    output = block(features, time_embedding)
    output.square().mean().backward()

    assert features.grad is not None
    assert time_embedding.grad is not None
    assert torch.isfinite(features.grad).all()
    assert torch.isfinite(time_embedding.grad).all()


def test_all_trainable_parameters_receive_gradients():
    block = TimeConditionedResidualBlock(32, 64, 128)

    features = torch.randn(2, 32, 24)
    time_embedding = torch.randn(2, 128)

    block(features, time_embedding).square().mean().backward()

    for name, parameter in block.named_parameters():
        assert parameter.grad is not None, f"Missing gradient: {name}"
        assert torch.isfinite(parameter.grad).all(), name


def test_same_channels_use_identity_residual_projection():
    block = TimeConditionedResidualBlock(32, 32, 64)

    assert isinstance(block.residual_projection, torch.nn.Identity)


def test_different_channels_use_projection():
    block = TimeConditionedResidualBlock(32, 64, 128)

    assert isinstance(block.residual_projection, torch.nn.Conv1d)


def test_dropout_is_disabled_in_evaluation_mode():
    block = TimeConditionedResidualBlock(
        32,
        32,
        64,
        dropout=0.5,
    )
    block.eval()

    features = torch.randn(2, 32, 16)
    time_embedding = torch.randn(2, 64)

    first = block(features, time_embedding)
    second = block(features, time_embedding)

    assert torch.equal(first, second)


@pytest.mark.parametrize(
    "in_channels,out_channels,time_dim",
    [
        (1, 32, 64),
        (32, 1, 64),
        (32, 64, 1),
        (0, 32, 64),
        (32, 0, 64),
        (32, 64, 0),
        (True, 32, 64),
        (32, False, 64),
    ],
)
def test_invalid_channel_dimensions(in_channels, out_channels, time_dim):
    with pytest.raises(ValueError):
        TimeConditionedResidualBlock(
            in_channels,
            out_channels,
            time_dim,
        )


@pytest.mark.parametrize("dropout", [-0.1, 1.0, 2.0, float("nan"), True])
def test_invalid_dropout(dropout):
    with pytest.raises(ValueError):
        TimeConditionedResidualBlock(32, 32, 64, dropout=dropout)


def test_non_tensor_features_are_rejected():
    block = TimeConditionedResidualBlock(32, 32, 64)

    with pytest.raises(TypeError):
        block([[1.0]], torch.randn(1, 64))


def test_non_tensor_time_embedding_is_rejected():
    block = TimeConditionedResidualBlock(32, 32, 64)

    with pytest.raises(TypeError):
        block(torch.randn(1, 32, 8), [[1.0]])


def test_wrong_feature_dimensions_are_rejected():
    block = TimeConditionedResidualBlock(32, 32, 64)

    with pytest.raises(ValueError):
        block(torch.randn(2, 32), torch.randn(2, 64))


def test_wrong_time_embedding_dimensions_are_rejected():
    block = TimeConditionedResidualBlock(32, 32, 64)

    with pytest.raises(ValueError):
        block(torch.randn(2, 32, 8), torch.randn(2, 64, 1))


def test_wrong_input_channels_are_rejected():
    block = TimeConditionedResidualBlock(32, 32, 64)

    with pytest.raises(ValueError):
        block(torch.randn(2, 16, 8), torch.randn(2, 64))


def test_mismatched_batch_sizes_are_rejected():
    block = TimeConditionedResidualBlock(32, 32, 64)

    with pytest.raises(ValueError):
        block(torch.randn(2, 32, 8), torch.randn(3, 64))


def test_wrong_embedding_dimension_is_rejected():
    block = TimeConditionedResidualBlock(32, 32, 64)

    with pytest.raises(ValueError):
        block(torch.randn(2, 32, 8), torch.randn(2, 32))


def test_empty_batch_is_rejected():
    block = TimeConditionedResidualBlock(32, 32, 64)

    with pytest.raises(ValueError):
        block(torch.randn(0, 32, 8), torch.randn(0, 64))


def test_empty_sequence_is_rejected():
    block = TimeConditionedResidualBlock(32, 32, 64)

    with pytest.raises(ValueError):
        block(torch.randn(2, 32, 0), torch.randn(2, 64))


def test_integer_features_are_rejected():
    block = TimeConditionedResidualBlock(32, 32, 64)

    with pytest.raises(TypeError):
        block(torch.ones(2, 32, 8, dtype=torch.long), torch.randn(2, 64))


def test_mismatched_dtypes_are_rejected():
    block = TimeConditionedResidualBlock(32, 32, 64)

    with pytest.raises(ValueError):
        block(
            torch.randn(2, 32, 8),
            torch.randn(2, 64, dtype=torch.float64),
        )


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), -float("inf")],
)
def test_non_finite_features_are_rejected(bad_value):
    block = TimeConditionedResidualBlock(32, 32, 64)

    features = torch.randn(2, 32, 8)
    features[0, 0, 0] = bad_value

    with pytest.raises(ValueError):
        block(features, torch.randn(2, 64))


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), -float("inf")],
)
def test_non_finite_time_embeddings_are_rejected(bad_value):
    block = TimeConditionedResidualBlock(32, 32, 64)

    time_embedding = torch.randn(2, 64)
    time_embedding[0, 0] = bad_value

    with pytest.raises(ValueError):
        block(torch.randn(2, 32, 8), time_embedding)


def test_group_normalization_handles_non_power_of_two_channels():
    block = TimeConditionedResidualBlock(30, 45, 64)

    output = block(torch.randn(2, 30, 16), torch.randn(2, 64))

    assert output.shape == (2, 45, 16)
    assert torch.isfinite(output).all()
