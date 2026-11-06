import pytest

from core.architectures.sequence_autoencoder import (
    SequenceAutoencoder,
    SequenceAutoencoderArchitecture,
    SequenceVAE,
    SequenceVAEArchitecture,
)


@pytest.fixture
def valid_config():
    return {
        "input_dim": 16,
        "latent_dim": 8,
        "d_model": 32,
        "n_heads": 4,
        "n_layers": 2,
        "d_ff": 64,
        "max_sequence_length": 32,
        "dropout": 0.0,
        "activation": "gelu",
        "normalization": "layernorm",
    }


@pytest.mark.parametrize(
    ("adapter_class", "expected_class"),
    [
        (SequenceAutoencoderArchitecture, SequenceAutoencoder),
        (SequenceVAEArchitecture, SequenceVAE),
    ],
)
def test_adapter_builds_correct_model(
    adapter_class, expected_class, valid_config
):
    adapter = adapter_class()
    model = adapter.build_model(valid_config)

    assert isinstance(model, expected_class)
    assert model.input_dim == 16
    assert model.latent_dim == 8
    assert model.max_sequence_length == 32


@pytest.mark.parametrize(
    "adapter_class",
    [SequenceAutoencoderArchitecture, SequenceVAEArchitecture],
)
def test_adapter_accepts_rmsnorm(adapter_class, valid_config):
    valid_config["normalization"] = "rmsnorm"

    adapter = adapter_class()
    model = adapter.build_model(valid_config)

    assert model is not None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("input_dim", 0),
        ("input_dim", -1),
        ("input_dim", True),
        ("input_dim", 16.5),
        ("latent_dim", 0),
        ("latent_dim", -1),
        ("d_model", 0),
        ("d_model", True),
        ("n_heads", 0),
        ("n_heads", 3),
        ("n_layers", 0),
        ("d_ff", 0),
        ("max_sequence_length", 0),
    ],
)
@pytest.mark.parametrize(
    "adapter_class",
    [SequenceAutoencoderArchitecture, SequenceVAEArchitecture],
)
def test_adapter_rejects_invalid_integer_configuration(
    adapter_class, valid_config, field, value
):
    valid_config[field] = value

    with pytest.raises(ValueError):
        adapter_class().build_model(valid_config)


@pytest.mark.parametrize("dropout", [-0.1, 1.0, float("inf"), float("nan"), True])
@pytest.mark.parametrize(
    "adapter_class",
    [SequenceAutoencoderArchitecture, SequenceVAEArchitecture],
)
def test_adapter_rejects_invalid_dropout(
    adapter_class, valid_config, dropout
):
    valid_config["dropout"] = dropout

    with pytest.raises(ValueError):
        adapter_class().build_model(valid_config)


@pytest.mark.parametrize("activation", ["tanh", "invalid", None, 123])
@pytest.mark.parametrize(
    "adapter_class",
    [SequenceAutoencoderArchitecture, SequenceVAEArchitecture],
)
def test_adapter_rejects_invalid_activation(
    adapter_class, valid_config, activation
):
    valid_config["activation"] = activation

    with pytest.raises(ValueError):
        adapter_class().build_model(valid_config)


@pytest.mark.parametrize("normalization", ["batchnorm", "invalid", None, 123])
@pytest.mark.parametrize(
    "adapter_class",
    [SequenceAutoencoderArchitecture, SequenceVAEArchitecture],
)
def test_adapter_rejects_invalid_normalization(
    adapter_class, valid_config, normalization
):
    valid_config["normalization"] = normalization

    with pytest.raises(ValueError):
        adapter_class().build_model(valid_config)


@pytest.mark.parametrize(
    "adapter_class",
    [SequenceAutoencoderArchitecture, SequenceVAEArchitecture],
)
def test_adapter_rejects_non_dictionary_config(adapter_class):
    with pytest.raises(ValueError):
        adapter_class().build_model(None)


@pytest.mark.parametrize(
    "adapter_class",
    [SequenceAutoencoderArchitecture, SequenceVAEArchitecture],
)
def test_adapter_uses_default_configuration(adapter_class):
    model = adapter_class().build_model({
        "input_dim": 16,
        "latent_dim": 8,
    })

    assert model.input_dim == 16
    assert model.latent_dim == 8
    assert model.max_sequence_length == 512
