import pytest
import torch

from core.architectures.s4.architecture import S4Architecture
from core.architectures.s4.model import AgronS4
from core.interfaces import ArchitectureInterface, SequenceEncoderInterface


@pytest.fixture
def architecture():
    return S4Architecture()


@pytest.fixture
def valid_config():
    return {
        "vocab_size": 128,
        "d_model": 16,
        "n_layers": 2,
        "state_dimension": 8,
        "expansion_factor": 2,
        "dropout": 0.1,
        "padding_idx": 0,
    }


def test_architecture_implements_interface(architecture):
    assert isinstance(architecture, ArchitectureInterface)


def test_architecture_name(architecture):
    assert architecture.architecture_name == "s4"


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
    ["n_layers", "state_dimension", "expansion_factor"],
)
@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
def test_invalid_integer_options_are_rejected(
    architecture, valid_config, key, value
):
    config = valid_config.copy()
    config[key] = value

    with pytest.raises(ValueError, match=key):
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
    [-1, 128, 1.5, True, "0"],
)
def test_invalid_padding_index_is_rejected(
    architecture, valid_config, value
):
    config = valid_config.copy()
    config["padding_idx"] = value

    with pytest.raises(ValueError, match="padding_idx"):
        architecture.validate_config(config)


def test_none_padding_index_is_accepted(architecture, valid_config):
    config = valid_config.copy()
    config["padding_idx"] = None

    assert architecture.validate_config(config) is None


def test_model_is_built_successfully(architecture, valid_config):
    model = architecture.build_model(valid_config)

    assert isinstance(model, AgronS4)
    assert isinstance(model, SequenceEncoderInterface)
    assert model.output_dimension == 16


def test_model_uses_default_configuration(architecture):
    model = architecture.build_model({
        "vocab_size": 128,
        "d_model": 16,
    })

    assert model.output_dimension == 16
    assert model.token_embedding.padding_idx is None


def test_built_model_can_encode_tokens(architecture, valid_config):
    model = architecture.build_model(valid_config)
    tokens = torch.randint(0, 128, (2, 8))

    output = model.encode(tokens)

    assert output.shape == (2, 8, 16)


def test_build_model_rejects_invalid_config(architecture):
    with pytest.raises(ValueError, match="vocab_size"):
        architecture.build_model({
            "vocab_size": 0,
            "d_model": 16,
        })


def test_padding_index_is_preserved(architecture, valid_config):
    model = architecture.build_model(valid_config)

    assert model.token_embedding.padding_idx == 0


def test_config_defaults_are_applied(architecture):
    model = architecture.build_model({
        "vocab_size": 128,
        "d_model": 16,
    })

    assert model.n_layers == 4
