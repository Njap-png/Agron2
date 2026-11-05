import pytest

from core.architectures.rwkv.architecture import RWKVArchitecture
from core.architectures.rwkv.model import AgronRWKV


@pytest.fixture
def adapter():
    return RWKVArchitecture()


def test_architecture_name(adapter):
    assert adapter.architecture_name == "rwkv"


def test_build_model(adapter):
    model = adapter.build_model({
        "vocab_size": 128,
        "d_model": 32,
        "n_layers": 2,
    })

    assert isinstance(model, AgronRWKV)


def test_build_model_default_configuration(adapter):
    model = adapter.build_model({
        "vocab_size": 128,
        "d_model": 32,
    })

    assert model.context_length == 512
    assert model.n_layers == 4
    assert model.tie_embeddings is True


def test_build_model_custom_configuration(adapter):
    model = adapter.build_model({
        "vocab_size": 256,
        "context_length": 64,
        "d_model": 48,
        "n_layers": 3,
        "expansion_factor": 2,
        "dropout": 0.1,
        "initial_decay": 0.8,
        "norm_eps": 1e-5,
        "tie_embeddings": False,
        "padding_idx": 0,
    })

    assert model.vocab_size == 256
    assert model.context_length == 64
    assert model.d_model == 48
    assert model.n_layers == 3
    assert model.tie_embeddings is False


def test_zero_dropout_is_valid(adapter):
    adapter.validate_config({
        "vocab_size": 128,
        "d_model": 32,
        "dropout": 0.0,
    })


def test_positive_dropout_is_valid(adapter):
    adapter.validate_config({
        "vocab_size": 128,
        "d_model": 32,
        "dropout": 0.5,
    })


@pytest.mark.parametrize("key", ["vocab_size", "d_model"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
def test_invalid_required_dimensions(adapter, key, value):
    config = {"vocab_size": 128, "d_model": 32}
    config[key] = value

    with pytest.raises(ValueError):
        adapter.validate_config(config)


@pytest.mark.parametrize(
    "key",
    ["context_length", "n_layers", "expansion_factor"],
)
@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
def test_invalid_integer_options(adapter, key, value):
    config = {"vocab_size": 128, "d_model": 32}
    config[key] = value

    with pytest.raises(ValueError):
        adapter.validate_config(config)


@pytest.mark.parametrize("value", [-0.1, 1.0, 2.0, float("nan"), float("inf"), True, None])
def test_invalid_dropout(adapter, value):
    with pytest.raises(ValueError):
        adapter.validate_config({
            "vocab_size": 128,
            "d_model": 32,
            "dropout": value,
        })


@pytest.mark.parametrize("key", ["initial_decay", "norm_eps"])
@pytest.mark.parametrize("value", [0.0, -0.1, 1.0, 2.0, float("nan"), float("inf"), True, None])
def test_invalid_positive_numeric_options(adapter, key, value):
    config = {"vocab_size": 128, "d_model": 32}
    config[key] = value

    with pytest.raises(ValueError):
        adapter.validate_config(config)


@pytest.mark.parametrize("value", [True, 128, -1, 1.5])
def test_invalid_padding_index(adapter, value):
    with pytest.raises(ValueError):
        adapter.validate_config({
            "vocab_size": 128,
            "d_model": 32,
            "padding_idx": value,
        })


@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_invalid_tie_embeddings(adapter, value):
    with pytest.raises(ValueError):
        adapter.validate_config({
            "vocab_size": 128,
            "d_model": 32,
            "tie_embeddings": value,
        })


@pytest.mark.parametrize("config", [None, [], "rwkv", 123])
def test_non_dictionary_config_rejected(adapter, config):
    with pytest.raises(ValueError):
        adapter.validate_config(config)


def test_invalid_config_prevents_model_construction(adapter):
    with pytest.raises(ValueError):
        adapter.build_model({
            "vocab_size": 128,
            "d_model": 32,
            "dropout": 1.0,
        })
