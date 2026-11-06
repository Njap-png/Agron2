import pytest
import torch

from core.interfaces import ArchitectureInterface
from core.architectures.diffusion.architecture import DiffusionArchitecture
from core.architectures.diffusion.model import DiffusionModel


@pytest.fixture
def adapter():
    return DiffusionArchitecture()


def test_adapter_implements_architecture_interface(adapter):
    assert isinstance(adapter, ArchitectureInterface)


def test_architecture_name(adapter):
    assert adapter.architecture_name == "diffusion"


def test_default_configuration_is_valid(adapter):
    adapter.validate_config({})


def test_default_model_builds(adapter):
    model = adapter.build_model({})

    assert isinstance(model, DiffusionModel)
    assert model.input_channels == 1
    assert model.num_timesteps == 1000


def test_custom_configuration_builds(adapter):
    config = {
        "input_channels": 2,
        "hidden_channels": 16,
        "time_embedding_dim": 32,
        "num_residual_blocks": 2,
        "num_timesteps": 12,
        "schedule": "cosine",
        "dropout": 0.1,
        "max_period": 5000.0,
    }

    model = adapter.build_model(config)

    assert isinstance(model, DiffusionModel)
    assert model.input_channels == 2
    assert model.num_timesteps == 12
    assert model.scheduler.schedule == "cosine"


@pytest.mark.parametrize("schedule", ["linear", "cosine", "LINEAR", "COSINE"])
def test_supported_schedules(adapter, schedule):
    adapter.validate_config({"schedule": schedule})


@pytest.mark.parametrize(
    "config",
    [
        None,
        [],
        "diffusion",
        123,
    ],
)
def test_rejects_non_dictionary_config(adapter, config):
    with pytest.raises(ValueError):
        adapter.validate_config(config)


@pytest.mark.parametrize(
    "key",
    [
        "input_channels",
        "hidden_channels",
        "time_embedding_dim",
        "num_residual_blocks",
        "num_timesteps",
    ],
)
@pytest.mark.parametrize("value", [0, -1, 1.5, True, "4"])
def test_rejects_invalid_integer_options(adapter, key, value):
    with pytest.raises(ValueError):
        adapter.validate_config({key: value})


@pytest.mark.parametrize("value", [1, 0, -1])
def test_rejects_too_small_hidden_channels(adapter, value):
    with pytest.raises(ValueError):
        adapter.validate_config({"hidden_channels": value})


@pytest.mark.parametrize("value", [1, 0, -1])
def test_rejects_too_small_time_embedding_dim(adapter, value):
    with pytest.raises(ValueError):
        adapter.validate_config({"time_embedding_dim": value})


@pytest.mark.parametrize("value", [1, 0, -1])
def test_rejects_too_few_timesteps(adapter, value):
    with pytest.raises(ValueError):
        adapter.validate_config({"num_timesteps": value})


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.0, 2.0, float("inf"), float("nan"), True, "0.2"],
)
def test_rejects_invalid_dropout(adapter, value):
    with pytest.raises(ValueError):
        adapter.validate_config({"dropout": value})


@pytest.mark.parametrize(
    "value",
    [0, -1, float("inf"), float("nan"), True, "100"],
)
def test_rejects_invalid_max_period(adapter, value):
    with pytest.raises(ValueError):
        adapter.validate_config({"max_period": value})


@pytest.mark.parametrize("schedule", ["unknown", "", "quadratic", None, 123])
def test_rejects_invalid_schedule(adapter, schedule):
    with pytest.raises(ValueError):
        adapter.validate_config({"schedule": schedule})


@pytest.mark.parametrize(
    "key",
    ["beta_start", "beta_end"],
)
@pytest.mark.parametrize(
    "value",
    [0, -0.1, 1.0, 2.0, float("inf"), float("nan"), True, "0.01"],
)
def test_rejects_invalid_beta_values(adapter, key, value):
    with pytest.raises(ValueError):
        adapter.validate_config({key: value})


def test_rejects_beta_start_greater_than_beta_end(adapter):
    with pytest.raises(ValueError):
        adapter.validate_config({
            "beta_start": 0.5,
            "beta_end": 0.2,
        })


def test_rejects_equal_beta_values(adapter):
    with pytest.raises(ValueError):
        adapter.validate_config({
            "beta_start": 0.01,
            "beta_end": 0.01,
        })


@pytest.mark.parametrize(
    "value",
    [-1, float("inf"), float("nan"), True, "0.008"],
)
def test_rejects_invalid_cosine_offset(adapter, value):
    with pytest.raises(ValueError):
        adapter.validate_config({"cosine_offset": value})


def test_built_model_can_predict_noise(adapter):
    model = adapter.build_model({
        "input_channels": 2,
        "hidden_channels": 8,
        "time_embedding_dim": 16,
        "num_residual_blocks": 1,
        "num_timesteps": 8,
    })

    samples = torch.randn(3, 2, 16)
    timesteps = torch.tensor([1, 3, 6])

    prediction = model.denoiser(samples, timesteps)

    assert prediction.shape == samples.shape
    assert torch.isfinite(prediction).all()


def test_built_model_can_generate_sequences(adapter):
    model = adapter.build_model({
        "input_channels": 1,
        "hidden_channels": 8,
        "time_embedding_dim": 16,
        "num_residual_blocks": 1,
        "num_timesteps": 4,
    })

    generated = model.sample(
        batch_size=2,
        sequence_length=12,
        generator=torch.Generator().manual_seed(42),
    )

    assert generated.shape == (2, 1, 12)
    assert torch.isfinite(generated).all()
