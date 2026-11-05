import pytest
import torch

from core.architectures.gnn.architecture import GNNArchitecture
from core.architectures.gnn.model import AgronGNN


@pytest.fixture
def architecture():
    return GNNArchitecture()


@pytest.fixture
def valid_config():
    return {
        "vocab_size": 100,
        "d_model": 32,
        "n_layers": 2,
        "layer_type": "attention",
        "num_heads": 4,
        "dropout": 0.0,
    }


def test_architecture_name(architecture):
    assert architecture.architecture_name == "gnn"


def test_valid_configuration(architecture, valid_config):
    architecture.validate_config(valid_config)


def test_default_configuration_builds_model(architecture):
    model = architecture.build_model({
        "vocab_size": 100,
        "d_model": 32,
    })

    assert isinstance(model, AgronGNN)
    assert model.n_layers == 4
    assert model.layer_type == "attention"
    assert model.num_heads == 4


@pytest.mark.parametrize("layer_type", ["attention", "convolution"])
def test_builds_supported_layer_types(
    architecture,
    valid_config,
    layer_type,
):
    valid_config["layer_type"] = layer_type

    model = architecture.build_model(valid_config)

    assert isinstance(model, AgronGNN)
    assert model.layer_type == layer_type


def test_build_model_with_padding_index(architecture):
    model = architecture.build_model({
        "vocab_size": 100,
        "d_model": 32,
        "padding_idx": 0,
    })

    assert model.token_embedding.embedding.padding_idx == 0


def test_built_attention_model_forward(architecture, valid_config):
    model = architecture.build_model(valid_config)

    token_ids = torch.randint(0, 100, (2, 6))
    output = model(token_ids)

    assert output.shape == (2, 6, 32)


def test_built_convolution_model_forward(architecture, valid_config):
    valid_config["layer_type"] = "convolution"

    model = architecture.build_model(valid_config)

    token_ids = torch.randint(0, 100, (2, 6))
    output = model(token_ids)

    assert output.shape == (2, 6, 32)


def test_invalid_config_type(architecture):
    with pytest.raises(ValueError):
        architecture.validate_config(None)


@pytest.mark.parametrize(
    "key, value",
    [
        ("vocab_size", 0),
        ("vocab_size", -1),
        ("vocab_size", True),
        ("vocab_size", 10.5),
        ("d_model", 0),
        ("d_model", -1),
        ("d_model", True),
        ("d_model", 16.5),
        ("n_layers", 0),
        ("n_layers", -1),
        ("n_layers", True),
        ("num_heads", 0),
        ("num_heads", -1),
        ("num_heads", True),
    ],
)
def test_invalid_integer_options(
    architecture,
    valid_config,
    key,
    value,
):
    valid_config[key] = value

    with pytest.raises(ValueError):
        architecture.validate_config(valid_config)


@pytest.mark.parametrize("layer_type", ["unknown", "", None, 10])
def test_invalid_layer_type(
    architecture,
    valid_config,
    layer_type,
):
    valid_config["layer_type"] = layer_type

    with pytest.raises(ValueError):
        architecture.validate_config(valid_config)


def test_attention_dimension_must_be_divisible(
    architecture,
    valid_config,
):
    valid_config["d_model"] = 30

    with pytest.raises(ValueError):
        architecture.validate_config(valid_config)


def test_convolution_does_not_require_head_divisibility(
    architecture,
    valid_config,
):
    valid_config["d_model"] = 30
    valid_config["layer_type"] = "convolution"

    architecture.validate_config(valid_config)


@pytest.mark.parametrize(
    "dropout",
    [-0.1, 1.0, 2.0, True, "0.1", None],
)
def test_invalid_dropout(
    architecture,
    valid_config,
    dropout,
):
    valid_config["dropout"] = dropout

    with pytest.raises(ValueError):
        architecture.validate_config(valid_config)


@pytest.mark.parametrize(
    "padding_idx",
    [-1, 100, True, 1.5, "0"],
)
def test_invalid_padding_index(
    architecture,
    valid_config,
    padding_idx,
):
    valid_config["padding_idx"] = padding_idx

    with pytest.raises(ValueError):
        architecture.validate_config(valid_config)


def test_optional_padding_index_can_be_none(
    architecture,
    valid_config,
):
    valid_config["padding_idx"] = None

    architecture.validate_config(valid_config)


def test_custom_configuration_is_preserved(architecture):
    model = architecture.build_model({
        "vocab_size": 200,
        "d_model": 64,
        "n_layers": 3,
        "layer_type": "attention",
        "num_heads": 8,
        "dropout": 0.2,
        "padding_idx": 5,
    })

    assert model.vocab_size == 200
    assert model.d_model == 64
    assert model.n_layers == 3
    assert model.num_heads == 8
    assert model.dropout_rate == 0.2
    assert model.token_embedding.embedding.padding_idx == 5
