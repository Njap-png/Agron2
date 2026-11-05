import pytest
import torch
from torch import nn

from core.interfaces import ArchitectureInterface
from core.architectures.moe.architecture import MoEArchitecture
from core.architectures.moe.model import AgronMoE


@pytest.fixture
def adapter():
    return MoEArchitecture()


@pytest.fixture
def config():
    return {
        "vocab_size": 128,
        "d_model": 32,
        "num_experts": 4,
        "top_k": 2,
        "expert_hidden_dim": 64,
        "dropout": 0.0,
    }


def test_adapter_implements_architecture_interface(adapter):
    assert isinstance(adapter, ArchitectureInterface)


def test_architecture_name(adapter):
    assert adapter.architecture_name == "moe"


def test_valid_config_is_accepted(adapter, config):
    assert adapter.validate_config(config) is None


def test_build_model_returns_agron_moe(adapter, config):
    model = adapter.build_model(config)

    assert isinstance(model, AgronMoE)
    assert isinstance(model, nn.Module)


def test_build_model_produces_correct_output(adapter, config):
    model = adapter.build_model(config)

    output = model(torch.randint(0, 128, (2, 8)))

    assert output.shape == (2, 8, 32)


def test_default_optional_values(adapter):
    model = adapter.build_model({
        "vocab_size": 128,
        "d_model": 32,
    })

    assert model.num_experts == 4
    assert model.top_k == 2
    assert model.expert_hidden_dim == 128


def test_custom_configuration_is_preserved(adapter):
    model = adapter.build_model({
        "vocab_size": 256,
        "d_model": 64,
        "num_experts": 8,
        "top_k": 3,
        "expert_hidden_dim": 192,
        "dropout": 0.2,
        "activation": "gelu",
        "use_bias": False,
        "padding_idx": 0,
    })

    assert model.vocab_size == 256
    assert model.d_model == 64
    assert model.num_experts == 8
    assert model.top_k == 3
    assert model.expert_hidden_dim == 192
    assert model.padding_idx == 0


@pytest.mark.parametrize(
    "invalid_config",
    [
        None,
        [],
        "invalid",
        123,
    ],
)
def test_non_dictionary_config_is_rejected(adapter, invalid_config):
    with pytest.raises(TypeError):
        adapter.validate_config(invalid_config)


@pytest.mark.parametrize(
    "field",
    [
        "vocab_size",
        "d_model",
    ],
)
def test_required_fields_are_enforced(adapter, field):
    config = {
        "vocab_size": 128,
        "d_model": 32,
    }

    del config[field]

    with pytest.raises(ValueError):
        adapter.validate_config(config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("vocab_size", 0),
        ("vocab_size", -1),
        ("vocab_size", True),
        ("d_model", 0),
        ("d_model", -1),
        ("d_model", True),
        ("num_experts", 0),
        ("num_experts", -1),
        ("num_experts", True),
        ("top_k", 0),
        ("top_k", -1),
        ("top_k", True),
        ("expert_hidden_dim", 0),
        ("expert_hidden_dim", -1),
        ("expert_hidden_dim", True),
    ],
)
def test_invalid_integer_fields_are_rejected(adapter, field, value):
    with pytest.raises(ValueError):
        adapter.validate_config({
            "vocab_size": 128,
            "d_model": 32,
            field: value,
        })


def test_top_k_cannot_exceed_expert_count(adapter):
    with pytest.raises(ValueError):
        adapter.validate_config({
            "vocab_size": 128,
            "d_model": 32,
            "num_experts": 4,
            "top_k": 5,
        })


@pytest.mark.parametrize(
    "dropout",
    [-0.1, 1.0, 2.0, True, "0.1"],
)
def test_invalid_dropout_is_rejected(adapter, dropout):
    with pytest.raises(ValueError):
        adapter.validate_config({
            "vocab_size": 128,
            "d_model": 32,
            "dropout": dropout,
        })


@pytest.mark.parametrize(
    "activation",
    ["invalid", "tanh", "", None],
)
def test_invalid_activation_is_rejected(adapter, activation):
    with pytest.raises((ValueError, TypeError)):
        adapter.validate_config({
            "vocab_size": 128,
            "d_model": 32,
            "activation": activation,
        })


@pytest.mark.parametrize(
    "use_bias",
    [0, 1, "true", None],
)
def test_invalid_use_bias_is_rejected(adapter, use_bias):
    with pytest.raises(TypeError):
        adapter.validate_config({
            "vocab_size": 128,
            "d_model": 32,
            "use_bias": use_bias,
        })


@pytest.mark.parametrize(
    "padding_idx",
    [-1, 128, True, 1.5],
)
def test_invalid_padding_index_is_rejected(adapter, padding_idx):
    with pytest.raises(ValueError):
        adapter.validate_config({
            "vocab_size": 128,
            "d_model": 32,
            "padding_idx": padding_idx,
        })


def test_valid_padding_index_is_accepted(adapter):
    model = adapter.build_model({
        "vocab_size": 128,
        "d_model": 32,
        "padding_idx": 0,
    })

    assert model.padding_idx == 0
