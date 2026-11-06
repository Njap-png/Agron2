import pytest
import torch
import torch.nn.functional as F

from core.architectures.diffusion.model import DiffusionModel


@pytest.fixture
def model():
    return DiffusionModel(
        input_channels=1,
        hidden_channels=8,
        time_embedding_dim=16,
        num_residual_blocks=1,
        num_timesteps=8,
    )


@pytest.fixture
def clean_samples():
    return torch.randn(2, 1, 12)


def test_training_loss_is_finite(model, clean_samples):
    loss = model.training_loss(clean_samples)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_training_loss_matches_manual_mse(model, clean_samples):
    model.eval()

    timesteps = torch.tensor([2, 5])
    noise = torch.randn_like(clean_samples)

    noisy_samples, actual_noise = model.scheduler.add_noise(
        clean_samples,
        timesteps,
        noise=noise,
    )

    predicted_noise = model.denoiser(noisy_samples, timesteps)
    expected_loss = F.mse_loss(predicted_noise, actual_noise)

    actual_loss = model.training_loss(
        clean_samples,
        timesteps=timesteps,
        noise=noise,
    )

    torch.testing.assert_close(actual_loss, expected_loss)


def test_training_loss_supports_supplied_noise_and_timesteps(
    model,
    clean_samples,
):
    noise = torch.randn_like(clean_samples)
    timesteps = torch.tensor([1, 6])

    loss = model.training_loss(
        clean_samples,
        timesteps=timesteps,
        noise=noise,
    )

    assert torch.isfinite(loss)


def test_forward_returns_training_loss(model, clean_samples):
    loss = model(clean_samples)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_training_loss_supports_backward(model, clean_samples):
    loss = model.training_loss(clean_samples)
    loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]

    assert gradients

    for gradient in gradients:
        assert torch.isfinite(gradient).all()


def test_training_loss_is_reproducible_with_fixed_inputs(
    model,
    clean_samples,
):
    model.eval()

    noise = torch.randn_like(clean_samples)
    timesteps = torch.tensor([2, 4])

    first = model.training_loss(
        clean_samples,
        timesteps=timesteps,
        noise=noise,
    )

    second = model.training_loss(
        clean_samples,
        timesteps=timesteps,
        noise=noise,
    )

    torch.testing.assert_close(first, second)


def test_sampling_returns_expected_shape(model):
    samples = model.sample(
        batch_size=3,
        sequence_length=12,
    )

    assert samples.shape == (3, 1, 12)
    assert torch.isfinite(samples).all()


def test_sampling_is_reproducible(model):
    first = model.sample(
        batch_size=2,
        sequence_length=12,
        generator=torch.Generator().manual_seed(123),
    )

    second = model.sample(
        batch_size=2,
        sequence_length=12,
        generator=torch.Generator().manual_seed(123),
    )

    torch.testing.assert_close(first, second)


def test_sampling_uses_supplied_initial_noise(model):
    initial_noise = torch.randn(2, 1, 12)

    samples = model.sample(
        batch_size=2,
        sequence_length=12,
        initial_noise=initial_noise,
        generator=torch.Generator().manual_seed(10),
    )

    assert samples.shape == initial_noise.shape
    assert torch.isfinite(samples).all()


def test_sampling_does_not_modify_initial_noise(model):
    initial_noise = torch.randn(2, 1, 12)
    original = initial_noise.clone()

    model.sample(
        batch_size=2,
        sequence_length=12,
        initial_noise=initial_noise,
    )

    torch.testing.assert_close(initial_noise, original)


def test_sampling_preserves_training_mode(model):
    model.train()

    model.sample(
        batch_size=1,
        sequence_length=8,
    )

    assert model.training


def test_sampling_preserves_evaluation_mode(model):
    model.eval()

    model.sample(
        batch_size=1,
        sequence_length=8,
    )

    assert not model.training


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True])
def test_sampling_rejects_invalid_batch_size(model, batch_size):
    with pytest.raises(ValueError):
        model.sample(
            batch_size=batch_size,
            sequence_length=8,
        )


@pytest.mark.parametrize("sequence_length", [0, -1, 1.5, True])
def test_sampling_rejects_invalid_sequence_length(model, sequence_length):
    with pytest.raises(ValueError):
        model.sample(
            batch_size=1,
            sequence_length=sequence_length,
        )


def test_sampling_rejects_wrong_initial_noise_shape(model):
    with pytest.raises(ValueError):
        model.sample(
            batch_size=2,
            sequence_length=12,
            initial_noise=torch.randn(2, 2, 12),
        )


def test_sampling_rejects_non_tensor_initial_noise(model):
    with pytest.raises(TypeError):
        model.sample(
            batch_size=1,
            sequence_length=8,
            initial_noise=[1, 2, 3],
        )


def test_sampling_rejects_non_finite_initial_noise(model):
    initial_noise = torch.randn(1, 1, 8)
    initial_noise[0, 0, 0] = float("nan")

    with pytest.raises(ValueError):
        model.sample(
            batch_size=1,
            sequence_length=8,
            initial_noise=initial_noise,
        )


def test_training_rejects_wrong_input_dimensions(model):
    with pytest.raises(ValueError):
        model.training_loss(torch.randn(2, 12))


def test_training_rejects_wrong_channel_count(model):
    with pytest.raises(ValueError):
        model.training_loss(torch.randn(2, 3, 12))


def test_training_rejects_integer_samples(model):
    with pytest.raises(TypeError):
        model.training_loss(torch.ones(2, 1, 12, dtype=torch.int64))


def test_training_rejects_non_finite_samples(model):
    samples = torch.randn(2, 1, 12)
    samples[0, 0, 0] = float("inf")

    with pytest.raises(ValueError):
        model.training_loss(samples)


def test_training_rejects_empty_batch(model):
    with pytest.raises(ValueError):
        model.training_loss(torch.empty(0, 1, 12))


def test_training_rejects_empty_sequence(model):
    with pytest.raises(ValueError):
        model.training_loss(torch.empty(2, 1, 0))


@pytest.mark.parametrize(
    "timesteps",
    [
        torch.tensor([-1, 2]),
        torch.tensor([2, 8]),
    ],
)
def test_training_rejects_out_of_range_timesteps(
    model,
    clean_samples,
    timesteps,
):
    with pytest.raises(ValueError):
        model.training_loss(
            clean_samples,
            timesteps=timesteps,
        )


def test_training_rejects_wrong_timestep_batch_size(
    model,
    clean_samples,
):
    with pytest.raises(ValueError):
        model.training_loss(
            clean_samples,
            timesteps=torch.tensor([2]),
        )


def test_training_rejects_floating_point_timesteps(
    model,
    clean_samples,
):
    with pytest.raises(TypeError):
        model.training_loss(
            clean_samples,
            timesteps=torch.tensor([2.0, 4.0]),
        )


def test_training_rejects_wrong_noise_shape(model, clean_samples):
    with pytest.raises(ValueError):
        model.training_loss(
            clean_samples,
            noise=torch.randn(2, 1, 10),
        )


def test_training_rejects_integer_noise(model, clean_samples):
    with pytest.raises(TypeError):
        model.training_loss(
            clean_samples,
            noise=torch.ones_like(clean_samples, dtype=torch.int64),
        )


def test_training_rejects_non_finite_noise(model, clean_samples):
    noise = torch.randn_like(clean_samples)
    noise[0, 0, 0] = float("nan")

    with pytest.raises(ValueError):
        model.training_loss(
            clean_samples,
            noise=noise,
        )
