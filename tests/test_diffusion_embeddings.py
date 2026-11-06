import pytest
import torch

from core.architectures.diffusion.embeddings import (
    SinusoidalTimeEmbedding,
)


@pytest.mark.parametrize("dimension", [1, 2, 3, 8, 32, 64, 128])
def test_embedding_output_shape_and_finiteness(dimension):
    embedding = SinusoidalTimeEmbedding(dimension)
    timesteps = torch.tensor([0, 1, 10, 100, 500, 999])

    output = embedding(timesteps)

    assert output.shape == (6, dimension)
    assert torch.isfinite(output).all()


def test_same_timestep_produces_same_embedding():
    embedding = SinusoidalTimeEmbedding(64)

    first = embedding(torch.tensor([100]))
    second = embedding(torch.tensor([100]))

    assert torch.equal(first, second)


def test_different_timesteps_produce_different_embeddings():
    embedding = SinusoidalTimeEmbedding(64)

    first = embedding(torch.tensor([100]))
    second = embedding(torch.tensor([900]))

    assert not torch.allclose(first, second)


def test_fractional_timesteps_are_supported():
    embedding = SinusoidalTimeEmbedding(32)

    output = embedding(torch.tensor([1.5, 2.5, 3.75]))

    assert output.shape == (3, 32)
    assert torch.isfinite(output).all()


def test_odd_embedding_dimension_is_padded():
    embedding = SinusoidalTimeEmbedding(5)

    output = embedding(torch.tensor([1, 2]))

    assert output.shape == (2, 5)
    assert torch.equal(output[:, -1], torch.zeros(2))


def test_dimension_one_returns_zeros():
    embedding = SinusoidalTimeEmbedding(1)

    output = embedding(torch.tensor([0, 10, 999]))

    assert output.shape == (3, 1)
    assert torch.equal(output, torch.zeros_like(output))


def test_embedding_supports_multiple_batches():
    embedding = SinusoidalTimeEmbedding(64)

    output = embedding(torch.arange(128))

    assert output.shape == (128, 64)


def test_embedding_uses_float32_output():
    embedding = SinusoidalTimeEmbedding(32)

    output = embedding(torch.tensor([1.0, 2.0], dtype=torch.float64))

    assert output.dtype == torch.float32


def test_frequencies_are_registered_buffers():
    embedding = SinusoidalTimeEmbedding(32)

    assert "frequencies" in dict(embedding.named_buffers())
    assert "frequencies" not in dict(embedding.named_parameters())


@pytest.mark.parametrize("dimension", [0, -1, -32, 1.5, True])
def test_invalid_embedding_dimensions_are_rejected(dimension):
    with pytest.raises(ValueError):
        SinusoidalTimeEmbedding(dimension)


@pytest.mark.parametrize("max_period", [0, -1, float("inf"), float("nan"), True])
def test_invalid_max_period_is_rejected(max_period):
    with pytest.raises(ValueError):
        SinusoidalTimeEmbedding(32, max_period=max_period)


def test_non_tensor_timesteps_are_rejected():
    embedding = SinusoidalTimeEmbedding(32)

    with pytest.raises(TypeError):
        embedding([1, 2, 3])


def test_wrong_timestep_dimensions_are_rejected():
    embedding = SinusoidalTimeEmbedding(32)

    with pytest.raises(ValueError):
        embedding(torch.tensor([[1, 2], [3, 4]]))


def test_empty_timesteps_are_rejected():
    embedding = SinusoidalTimeEmbedding(32)

    with pytest.raises(ValueError):
        embedding(torch.tensor([]))


@pytest.mark.parametrize(
    "timesteps",
    [
        torch.tensor([float("nan")]),
        torch.tensor([float("inf")]),
        torch.tensor([-float("inf")]),
    ],
)
def test_non_finite_timesteps_are_rejected(timesteps):
    embedding = SinusoidalTimeEmbedding(32)

    with pytest.raises(ValueError):
        embedding(timesteps)


def test_unsupported_timestep_dtype_is_rejected():
    embedding = SinusoidalTimeEmbedding(32)

    with pytest.raises(TypeError):
        embedding(torch.tensor([True, False]))


def test_embedding_frequencies_are_finite():
    embedding = SinusoidalTimeEmbedding(128)

    assert torch.isfinite(embedding.frequencies).all()


def test_embedding_moves_with_module():
    embedding = SinusoidalTimeEmbedding(32)
    embedding = embedding.to("cpu")

    assert embedding.frequencies.device.type == "cpu"

    output = embedding(torch.tensor([1, 2]))

    assert output.device.type == "cpu"
