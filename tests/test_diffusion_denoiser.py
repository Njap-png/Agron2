import pytest
import torch

from core.architectures.diffusion.denoiser import DiffusionDenoiser


@pytest.mark.parametrize(
    "channels,hidden,blocks,batch,length",
    [
        (1, 32, 2, 2, 32),
        (2, 64, 3, 4, 64),
        (4, 32, 1, 8, 16),
        (3, 16, 2, 1, 8),
        (1, 8, 1, 1, 1),
    ],
)
def test_denoiser_output_shape(channels, hidden, blocks, batch, length):
    model = DiffusionDenoiser(
        input_channels=channels,
        hidden_channels=hidden,
        num_residual_blocks=blocks,
    )

    samples = torch.randn(batch, channels, length)
    timesteps = torch.randint(0, 1000, (batch,))

    output = model(samples, timesteps)

    assert output.shape == samples.shape
    assert torch.isfinite(output).all()


def test_input_gradients_propagate():
    model = DiffusionDenoiser(
        input_channels=2,
        hidden_channels=32,
        num_residual_blocks=2,
    )

    samples = torch.randn(2, 2, 24, requires_grad=True)
    timesteps = torch.tensor([10, 500])

    model(samples, timesteps).square().mean().backward()

    assert samples.grad is not None
    assert torch.isfinite(samples.grad).all()


def test_all_model_parameters_receive_gradients():
    model = DiffusionDenoiser(
        input_channels=2,
        hidden_channels=32,
        num_residual_blocks=2,
    )

    samples = torch.randn(2, 2, 24)
    timesteps = torch.tensor([10, 500])

    model(samples, timesteps).square().mean().backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, f"Missing gradient: {name}"
        assert torch.isfinite(parameter.grad).all(), name


def test_different_timesteps_can_produce_different_predictions():
    model = DiffusionDenoiser(hidden_channels=32, num_residual_blocks=2)
    model.eval()

    samples = torch.randn(1, 1, 32)

    first = model(samples, torch.tensor([10]))
    second = model(samples, torch.tensor([900]))

    assert not torch.allclose(first, second)


def test_repeated_inputs_produce_deterministic_predictions():
    model = DiffusionDenoiser(hidden_channels=32, num_residual_blocks=2)
    model.eval()

    samples = torch.randn(2, 1, 32)
    timesteps = torch.tensor([100, 500])

    first = model(samples, timesteps)
    second = model(samples, timesteps)

    assert torch.equal(first, second)


def test_dropout_is_disabled_in_evaluation_mode():
    model = DiffusionDenoiser(
        hidden_channels=32,
        num_residual_blocks=2,
        dropout=0.5,
    )
    model.eval()

    samples = torch.randn(2, 1, 32)
    timesteps = torch.tensor([100, 500])

    first = model(samples, timesteps)
    second = model(samples, timesteps)

    assert torch.equal(first, second)


def test_dropout_is_active_during_training():
    torch.manual_seed(1234)

    model = DiffusionDenoiser(
        hidden_channels=32,
        num_residual_blocks=2,
        dropout=0.5,
    )
    model.train()

    samples = torch.randn(2, 1, 32)
    timesteps = torch.tensor([100, 500])

    first = model(samples, timesteps)
    second = model(samples, timesteps)

    assert not torch.equal(first, second)


def test_float_timesteps_are_supported():
    model = DiffusionDenoiser(hidden_channels=32)

    samples = torch.randn(2, 1, 16)
    timesteps = torch.tensor([10.5, 500.25])

    output = model(samples, timesteps)

    assert output.shape == samples.shape
    assert torch.isfinite(output).all()


def test_float64_timesteps_are_supported():
    model = DiffusionDenoiser(hidden_channels=32)

    samples = torch.randn(2, 1, 16)
    timesteps = torch.tensor([10.0, 500.0], dtype=torch.float64)

    output = model(samples, timesteps)

    assert output.shape == samples.shape
    assert torch.isfinite(output).all()


def test_model_has_expected_number_of_residual_blocks():
    model = DiffusionDenoiser(num_residual_blocks=5)

    assert len(model.residual_blocks) == 5


def test_noisy_samples_are_not_modified_in_place():
    model = DiffusionDenoiser(hidden_channels=32)

    samples = torch.randn(2, 1, 16)
    original = samples.clone()

    model(samples, torch.tensor([10, 500]))

    assert torch.equal(samples, original)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_channels": 0},
        {"input_channels": -1},
        {"input_channels": True},
        {"input_channels": 1.5},
        {"hidden_channels": 0},
        {"hidden_channels": 1},
        {"hidden_channels": -1},
        {"hidden_channels": True},
        {"time_embedding_dim": 0},
        {"time_embedding_dim": 1},
        {"time_embedding_dim": True},
        {"num_residual_blocks": 0},
        {"num_residual_blocks": -1},
        {"num_residual_blocks": True},
        {"num_residual_blocks": 1.5},
    ],
)
def test_invalid_integer_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        DiffusionDenoiser(**kwargs)


@pytest.mark.parametrize(
    "dropout",
    [-0.1, 1.0, 2.0, float("nan"), float("inf"), True],
)
def test_invalid_dropout_is_rejected(dropout):
    with pytest.raises(ValueError):
        DiffusionDenoiser(dropout=dropout)


@pytest.mark.parametrize(
    "max_period",
    [0, -1, float("nan"), float("inf"), True],
)
def test_invalid_max_period_is_rejected(max_period):
    with pytest.raises(ValueError):
        DiffusionDenoiser(max_period=max_period)


def test_non_tensor_samples_are_rejected():
    model = DiffusionDenoiser()

    with pytest.raises(TypeError):
        model([[1.0]], torch.tensor([1]))


def test_non_tensor_timesteps_are_rejected():
    model = DiffusionDenoiser()

    with pytest.raises(TypeError):
        model(torch.randn(1, 1, 8), [1])


def test_wrong_sample_dimensions_are_rejected():
    model = DiffusionDenoiser()

    with pytest.raises(ValueError):
        model(torch.randn(2, 8), torch.tensor([1, 2]))


def test_wrong_timestep_dimensions_are_rejected():
    model = DiffusionDenoiser()

    with pytest.raises(ValueError):
        model(torch.randn(2, 1, 8), torch.tensor([[1], [2]]))


def test_empty_batch_is_rejected():
    model = DiffusionDenoiser()

    with pytest.raises(ValueError):
        model(torch.randn(0, 1, 8), torch.empty(0, dtype=torch.long))


def test_empty_sequence_is_rejected():
    model = DiffusionDenoiser()

    with pytest.raises(ValueError):
        model(torch.randn(2, 1, 0), torch.tensor([1, 2]))


def test_wrong_input_channels_are_rejected():
    model = DiffusionDenoiser(input_channels=2)

    with pytest.raises(ValueError):
        model(torch.randn(2, 1, 8), torch.tensor([1, 2]))


def test_mismatched_batch_sizes_are_rejected():
    model = DiffusionDenoiser()

    with pytest.raises(ValueError):
        model(torch.randn(2, 1, 8), torch.tensor([1, 2, 3]))


def test_integer_samples_are_rejected():
    model = DiffusionDenoiser()

    with pytest.raises(TypeError):
        model(
            torch.ones(2, 1, 8, dtype=torch.long),
            torch.tensor([1, 2]),
        )


@pytest.mark.parametrize(
    "timesteps",
    [
        torch.tensor([True, False]),
        torch.tensor([1.0, float("nan")]),
        torch.tensor([1.0, float("inf")]),
        torch.tensor([1.0, -float("inf")]),
    ],
)
def test_invalid_timestep_values_are_rejected(timesteps):
    model = DiffusionDenoiser()

    with pytest.raises((TypeError, ValueError)):
        model(torch.randn(2, 1, 8), timesteps)


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), -float("inf")],
)
def test_non_finite_samples_are_rejected(bad_value):
    model = DiffusionDenoiser()

    samples = torch.randn(2, 1, 8)
    samples[0, 0, 0] = bad_value

    with pytest.raises(ValueError):
        model(samples, torch.tensor([1, 2]))


def test_model_supports_cpu_execution():
    model = DiffusionDenoiser().to("cpu")

    samples = torch.randn(2, 1, 16)
    timesteps = torch.tensor([10, 500])

    output = model(samples, timesteps)

    assert output.device.type == "cpu"
    assert torch.isfinite(output).all()


def test_model_parameters_are_trainable():
    model = DiffusionDenoiser()

    trainable = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    assert trainable
    assert all(parameter.numel() > 0 for parameter in trainable)
