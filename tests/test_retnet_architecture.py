import pytest

from core.architectures.retnet import AgronRetNet, RetNetArchitecture


@pytest.fixture
def adapter():
    return RetNetArchitecture()


def test_architecture_name(adapter):
    assert adapter.architecture_name == "retnet"


def test_build_model(adapter):
    model = adapter.build_model({
        "vocab_size": 128,
        "d_model": 32,
        "n_heads": 4,
        "n_layers": 2,
        "d_ff": 64,
    })

    assert isinstance(model, AgronRetNet)


def test_build_model_defaults(adapter):
    model = adapter.build_model({
        "vocab_size": 128,
        "d_model": 48,
        "n_heads": 6,
    })

    assert model.context_length == 512
    assert len(model.blocks) == 4
    assert model.tie_embeddings is True


def test_build_model_custom_configuration(adapter):
    model = adapter.build_model({
        "vocab_size": 256,
        "context_length": 64,
        "d_model": 48,
        "n_layers": 3,
        "n_heads": 6,
        "d_ff": 192,
        "dropout": 0.2,
        "layer_norm_eps": 1e-6,
        "tie_embeddings": False,
        "activation": "gelu",
        "normalization": "layernorm",
        "use_bias": False,
    })

    assert model.vocab_size == 256
    assert model.context_length == 64
    assert model.d_model == 48
    assert len(model.blocks) == 3
    assert model.tie_embeddings is False


@pytest.mark.parametrize("key", ["vocab_size", "d_model"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
def test_invalid_required_dimensions(adapter, key, value):
    config = {"vocab_size": 128, "d_model": 32, "n_heads": 4}
    config[key] = value

    with pytest.raises(ValueError):
        adapter.validate_config(config)


@pytest.mark.parametrize(
    "key",
    ["context_length", "n_layers", "n_heads", "d_ff"],
)
@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
def test_invalid_integer_options(adapter, key, value):
    config = {"vocab_size": 128, "d_model": 32, "n_heads": 4}
    config[key] = value

    with pytest.raises(ValueError):
        adapter.validate_config(config)


def test_invalid_head_divisibility(adapter):
    with pytest.raises(ValueError, match="divisible"):
        adapter.validate_config({
            "vocab_size": 128,
            "d_model": 30,
            "n_heads": 4,
        })


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.0, 2.0, float("nan"), float("inf"), True, None],
)
def test_invalid_dropout(adapter, value):
    with pytest.raises(ValueError):
        adapter.validate_config({
            "vocab_size": 128,
            "d_model": 32,
            "n_heads": 4,
            "dropout": value,
        })


@pytest.mark.parametrize(
    "value",
    [0, -1, float("nan"), float("inf"), True, None],
)
def test_invalid_normalization_epsilon(adapter, value):
    with pytest.raises(ValueError):
        adapter.validate_config({
            "vocab_size": 128,
            "d_model": 32,
            "n_heads": 4,
            "layer_norm_eps": value,
        })


@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_invalid_tie_embeddings(adapter, value):
    with pytest.raises(ValueError):
        adapter.validate_config({
            "vocab_size": 128,
            "d_model": 32,
            "n_heads": 4,
            "tie_embeddings": value,
        })


@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_invalid_use_bias(adapter, value):
    with pytest.raises(ValueError):
        adapter.validate_config({
            "vocab_size": 128,
            "d_model": 32,
            "n_heads": 4,
            "use_bias": value,
        })


@pytest.mark.parametrize("value", ["tanh", "invalid", None, 123])
def test_invalid_activation(adapter, value):
    with pytest.raises(ValueError):
        adapter.validate_config({
            "vocab_size": 128,
            "d_model": 32,
            "n_heads": 4,
            "activation": value,
        })


@pytest.mark.parametrize("value", ["batchnorm", "invalid", None, 123])
def test_invalid_normalization(adapter, value):
    with pytest.raises(ValueError):
        adapter.validate_config({
            "vocab_size": 128,
            "d_model": 32,
            "n_heads": 4,
            "normalization": value,
        })


@pytest.mark.parametrize("config", [None, [], "retnet", 123])
def test_non_dictionary_config_rejected(adapter, config):
    with pytest.raises(ValueError):
        adapter.validate_config(config)


def test_invalid_config_prevents_model_construction(adapter):
    with pytest.raises(ValueError):
        adapter.build_model({
            "vocab_size": 128,
            "d_model": 32,
            "n_heads": 4,
            "dropout": 1.0,
        })
