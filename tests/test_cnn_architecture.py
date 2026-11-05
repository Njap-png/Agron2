import pytest
import torch

from core.architectures.cnn.architecture import CNNArchitecture
from core.architectures.cnn.model import AgronCNN
from core.interfaces import ArchitectureInterface


def test_architecture_implements_interface():
    architecture = CNNArchitecture()
    assert isinstance(architecture, ArchitectureInterface)


def test_architecture_name():
    assert CNNArchitecture.architecture_name == "cnn"


def test_valid_configuration():
    architecture = CNNArchitecture()
    architecture.validate_config({
        "vocab_size": 100,
        "d_model": 32,
    })


def test_build_model():
    architecture = CNNArchitecture()

    model = architecture.build_model({
        "vocab_size": 100,
        "d_model": 32,
    })

    assert isinstance(model, AgronCNN)


def test_custom_configuration():
    architecture = CNNArchitecture()

    model = architecture.build_model({
        "vocab_size": 100,
        "d_model": 32,
        "n_layers": 3,
        "kernel_size": 5,
        "dilation_base": 3,
        "dropout": 0.2,
        "activation": "silu",
        "padding_idx": 0,
    })

    assert len(model.layers) == 3
    assert model.layers[0].kernel_size == 5
    assert model.layers[1].dilation == 3
    assert model.layers[2].dilation == 9


def test_built_model_forward():
    architecture = CNNArchitecture()

    model = architecture.build_model({
        "vocab_size": 100,
        "d_model": 32,
    })

    output = model(torch.randint(0, 100, (2, 12)))
    assert output.shape == (2, 12, 32)


@pytest.mark.parametrize("key", ["vocab_size", "d_model"])
@pytest.mark.parametrize("value", [0, -1, True])
def test_invalid_required_dimensions(key, value):
    architecture = CNNArchitecture()
    config = {"vocab_size": 100, "d_model": 32}
    config[key] = value

    with pytest.raises(ValueError):
        architecture.validate_config(config)


@pytest.mark.parametrize(
    "key",
    ["n_layers", "kernel_size", "dilation_base"],
)
@pytest.mark.parametrize("value", [0, -1, True])
def test_invalid_integer_options(key, value):
    architecture = CNNArchitecture()

    with pytest.raises(ValueError):
        architecture.validate_config({
            "vocab_size": 100,
            "d_model": 32,
            key: value,
        })


@pytest.mark.parametrize("dropout", [-0.1, 1.0, True])
def test_invalid_dropout(dropout):
    architecture = CNNArchitecture()

    with pytest.raises(ValueError):
        architecture.validate_config({
            "vocab_size": 100,
            "d_model": 32,
            "dropout": dropout,
        })


@pytest.mark.parametrize("activation", ["invalid", "tanh", ""])
def test_invalid_activation(activation):
    architecture = CNNArchitecture()

    with pytest.raises(ValueError):
        architecture.validate_config({
            "vocab_size": 100,
            "d_model": 32,
            "activation": activation,
        })


@pytest.mark.parametrize("padding_idx", [-1, 100, True])
def test_invalid_padding_index(padding_idx):
    architecture = CNNArchitecture()

    with pytest.raises(ValueError):
        architecture.validate_config({
            "vocab_size": 100,
            "d_model": 32,
            "padding_idx": padding_idx,
        })


def test_non_dictionary_configuration():
    architecture = CNNArchitecture()

    with pytest.raises(ValueError):
        architecture.validate_config(None)
