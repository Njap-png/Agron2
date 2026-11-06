import pytest
import torch

from core.architectures.diffusion.scheduler import (
    DiffusionNoiseScheduler,
)


@pytest.fixture(params=["linear", "cosine"])
def scheduler(request):
    return DiffusionNoiseScheduler(
        num_timesteps=100,
        schedule=request.param,
    )


def test_schedule_has_valid_coefficients(scheduler):
    assert scheduler.betas.shape == (100,)
    assert scheduler.alphas.shape == (100,)
    assert scheduler.alpha_cumprod.shape == (100,)

    assert torch.all(scheduler.betas > 0)
    assert torch.all(scheduler.betas < 1)
    assert torch.all(scheduler.alphas > 0)
    assert torch.all(scheduler.alphas < 1)

    assert torch.all(
        scheduler.alpha_cumprod[1:]
        < scheduler.alpha_cumprod[:-1]
    )


def test_schedule_coefficients_are_finite(scheduler):
    for name, buffer in scheduler.named_buffers():
        assert torch.isfinite(buffer).all(), name


@pytest.mark.parametrize(
    "shape",
    [
        (2, 8),
        (4, 16, 8),
        (2, 3, 8, 8),
    ],
)
def test_add_noise_supports_multiple_dimensions(scheduler, shape):
    samples = torch.randn(shape)
    timesteps = torch.randint(0, 100, (shape[0],))

    noisy, noise = scheduler.add_noise(samples, timesteps)

    assert noisy.shape == shape
    assert noise.shape == shape
    assert torch.isfinite(noisy).all()


def test_add_noise_matches_forward_equation(scheduler):
    samples = torch.randn(3, 12, 8)
    noise = torch.randn_like(samples)
    timesteps = torch.tensor([0, 25, 99])

    noisy, returned_noise = scheduler.add_noise(
        samples,
        timesteps,
        noise=noise,
    )

    signal = scheduler.sqrt_alpha_cumprod[timesteps].view(3, 1, 1)
    noise_scale = (
        scheduler.sqrt_one_minus_alpha_cumprod[timesteps]
        .view(3, 1, 1)
    )

    expected = signal * samples + noise_scale * noise

    assert torch.equal(returned_noise, noise)
    assert torch.allclose(noisy, expected, atol=1e-6)


def test_first_timestep_preserves_most_of_signal(scheduler):
    samples = torch.ones(2, 8, 4)
    noise = torch.zeros_like(samples)
    timesteps = torch.zeros(2, dtype=torch.long)

    noisy, _ = scheduler.add_noise(
        samples,
        timesteps,
        noise=noise,
    )

    assert torch.allclose(
        noisy,
        scheduler.sqrt_alpha_cumprod[0] * samples,
    )


def test_final_cosine_timestep_is_nearly_fully_noised():
    scheduler = DiffusionNoiseScheduler(
        num_timesteps=1000,
        schedule="cosine",
    )

    assert scheduler.alpha_cumprod[-1] < 1e-4


def test_explicit_noise_is_reproducible(scheduler):
    samples = torch.randn(2, 8, 4)
    noise = torch.randn_like(samples)
    timesteps = torch.tensor([10, 50])

    first, _ = scheduler.add_noise(samples, timesteps, noise=noise)
    second, _ = scheduler.add_noise(samples, timesteps, noise=noise)

    assert torch.equal(first, second)


def test_generator_reproduces_random_noise(scheduler):
    samples = torch.randn(2, 8, 4)
    timesteps = torch.tensor([10, 50])

    generator_a = torch.Generator().manual_seed(123)
    generator_b = torch.Generator().manual_seed(123)

    first, first_noise = scheduler.add_noise(
        samples,
        timesteps,
        generator=generator_a,
    )

    second, second_noise = scheduler.add_noise(
        samples,
        timesteps,
        generator=generator_b,
    )

    assert torch.equal(first_noise, second_noise)
    assert torch.equal(first, second)


def test_sampling_timesteps_has_valid_range(scheduler):
    timesteps = scheduler.sample_timesteps(100)

    assert timesteps.shape == (100,)
    assert timesteps.dtype == torch.long
    assert torch.all(timesteps >= 0)
    assert torch.all(timesteps < 100)


def test_sampling_timesteps_is_reproducible(scheduler):
    first_generator = torch.Generator().manual_seed(42)
    second_generator = torch.Generator().manual_seed(42)

    first = scheduler.sample_timesteps(
        32,
        generator=first_generator,
    )

    second = scheduler.sample_timesteps(
        32,
        generator=second_generator,
    )

    assert torch.equal(first, second)


def test_extract_broadcasts_coefficients(scheduler):
    reference = torch.randn(3, 8, 16)
    timesteps = torch.tensor([0, 20, 99])

    extracted = scheduler.extract(
        scheduler.sqrt_alpha_cumprod,
        timesteps,
        reference,
    )

    assert extracted.shape == (3, 1, 1)


def test_gradients_flow_through_clean_samples(scheduler):
    samples = torch.randn(2, 8, 4, requires_grad=True)
    timesteps = torch.tensor([10, 50])

    noisy, _ = scheduler.add_noise(samples, timesteps)
    noisy.square().mean().backward()

    assert samples.grad is not None
    assert torch.isfinite(samples.grad).all()
    assert torch.count_nonzero(samples.grad) > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_timesteps": 1},
        {"num_timesteps": 0},
        {"num_timesteps": -1},
        {"num_timesteps": True},
        {"num_timesteps": 2.5},
        {"schedule": "unknown"},
        {"schedule": ""},
        {"beta_start": 0},
        {"beta_start": 1},
        {"beta_start": float("nan")},
        {"beta_end": 0},
        {"beta_end": 1},
        {"beta_start": 0.02, "beta_end": 0.01},
        {"cosine_offset": -1},
        {"cosine_offset": float("inf")},
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    config = {
        "num_timesteps": 100,
        "schedule": "linear",
    }
    config.update(kwargs)

    with pytest.raises(ValueError):
        DiffusionNoiseScheduler(**config)


def test_invalid_clean_sample_dtype_is_rejected(scheduler):
    samples = torch.ones(2, 8, dtype=torch.long)
    timesteps = torch.tensor([10, 20])

    with pytest.raises(TypeError):
        scheduler.add_noise(samples, timesteps)


def test_invalid_noise_shape_is_rejected(scheduler):
    samples = torch.randn(2, 8)
    noise = torch.randn(2, 7)
    timesteps = torch.tensor([10, 20])

    with pytest.raises(ValueError, match="same shape"):
        scheduler.add_noise(samples, timesteps, noise=noise)


def test_invalid_timestep_range_is_rejected(scheduler):
    samples = torch.randn(2, 8)

    with pytest.raises(ValueError, match="outside"):
        scheduler.add_noise(
            samples,
            torch.tensor([0, 100]),
        )


def test_timestep_batch_mismatch_is_rejected(scheduler):
    samples = torch.randn(2, 8)

    with pytest.raises(ValueError, match="batch size"):
        scheduler.add_noise(
            samples,
            torch.tensor([10]),
        )


def test_invalid_timestep_dtype_is_rejected(scheduler):
    samples = torch.randn(2, 8)

    with pytest.raises(TypeError, match="int32 or int64"):
        scheduler.add_noise(
            samples,
            torch.tensor([10.0, 20.0]),
        )


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_invalid_sampling_batch_size_is_rejected(
    scheduler,
    batch_size,
):
    with pytest.raises(ValueError):
        scheduler.sample_timesteps(batch_size)


def test_buffers_move_with_scheduler():
    scheduler = DiffusionNoiseScheduler(num_timesteps=100)

    scheduler = scheduler.to(torch.device("cpu"))

    for buffer in scheduler.buffers():
        assert buffer.device.type == "cpu"
