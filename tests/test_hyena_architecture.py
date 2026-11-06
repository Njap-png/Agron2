import pytest

from core.architectures.hyena.architecture import HyenaArchitecture
from core.architectures.hyena.model import AgronHyena
from core.interfaces import ArchitectureInterface, SequenceEncoderInterface


@pytest.fixture
def architecture():
    return HyenaArchitecture()


@pytest.fixture
def valid_config():
    return {
        "vocab_size": 128,
        "d_model": 16,
        "max_length": 32,
        "n_layers": 2,
        "d_ff": 32,
        "filter_hidden_dimension": 8,
        "filter_layers": 2,
        "dropout": 0.1,
        "norm_eps": 1e-6,
    }


def test_architecture_implements_interface(architecture):
    assert isinstance(architecture, ArchitectureInterface)


def test_architecture_name(architecture):
    assert architecture.architecture_name == "hyena"


def test_valid_config_is_accepted(architecture, valid_config):
    assert architecture.validate_config(valid_config) is None


def test_non_dictionary_config_is_rejected(architecture):
    with pytest.raises(ValueError, match="dictionary"):
        architecture.validate_config(None)


@pytest.mark.parametrize("key", ["vocab_size", "d_model"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
def test_invalid_required_dimensions_are_rejected(
    architecture, valid_config, key, value
):
    config = valid_config.copy()
    config[key] = value

    with pytest.raises(ValueError, match=key):
        architecture.validate_config(config)


@pytest.mark.parametrize(
    "key",
    [
        "max_length",
        "n_layers",
        "d_ff",
        "filter_hidden_dimension",
        "filter_layers",
    ],
)
@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_invalid_integer_options_are_rejected(
    architecture, valid_config, key, value
):
    config = valid_config.copy()
    config[key] = value

    with pytest.raises(ValueError, match=key):
        architecture.validate_config(config)


def test_filter_layers_must_be_at_least_two(
    architecture, valid_config
):
    config = valid_config.copy()
    config["filter_layers"] = 1

    with pytest.raises(ValueError, match="at least 2"):
        architecture.validate_config(config)


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.0, float("inf"), float("nan"), True, "0.2"],
)
def test_invalid_dropout_is_rejected(
    architecture, valid_config, value
):
    config = valid_config.copy()
    config["dropout"] = value

    with pytest.raises(ValueError, match="dropout"):
        architecture.validate_config(config)


@pytest.mark.parametrize(
    "value",
    [0.0, -1.0, float("inf"), float("nan"), True, "1e-6"],
)
def test_invalid_norm_eps_is_rejected(
    architecture, valid_config, value
):
    config = valid_config.copy()
    config["norm_eps"] = value

    with pytest.raises(ValueError, match="norm_eps"):
        architecture.validate_config(config)


@pytest.mark.parametrize("value", [-1, 128, 1.5, True])
def test_invalid_padding_index_is_rejected(
    architecture, valid_config, value
):
    config = valid_config.copy()
    config["padding_idx"] = value

    with pytest.raises(ValueError, match="padding_idx"):
        architecture.validate_config(config)


def test_model_is_built_successfully(architecture, valid_config):
    model = architecture.build_model(valid_config)

    assert isinstance(model, AgronHyena)
    assert isinstance(model, SequenceEncoderInterface)
    assert model.output_dimension == 16


def test_model_uses_default_configuration(architecture):
    model = architecture.build_model({
        "vocab_size": 128,
        "d_model": 16,
    })

    assert model.max_length == 512
    assert model.n_layers == 4
    assert model.output_dimension == 16


def test_built_model_can_encode_tokens(architecture, valid_config):
    model = architecture.build_model(valid_config)
    output = model.encode(
        __import__("torch").randint(0, 128, (2, 8))
    )

    assert output.shape == (2, 8, 16)


def test_build_model_rejects_invalid_config(architecture):
    with pytest.raises(ValueError, match="vocab_size"):
        architecture.build_model({
            "vocab_size": 0,
            "d_model": 16,
        })
