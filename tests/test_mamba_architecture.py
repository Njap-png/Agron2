import pytest

from core.architectures.mamba.architecture import MambaArchitecture
from core.architectures.mamba.model import AgronMamba


def create_adapter():
    return MambaArchitecture()


def valid_config():
    return {
        "vocab_size": 100,
        "d_model": 16,
        "n_layers": 2,
        "state_dimension": 4,
        "expansion_factor": 2,
        "convolution_kernel": 4,
        "dt_rank": 2,
        "dropout": 0.1,
        "padding_idx": 0,
    }


def test_architecture_name():
    assert MambaArchitecture.architecture_name == "mamba"


def test_validate_valid_config():
    adapter = create_adapter()

    assert adapter.validate_config(valid_config()) is None


def test_build_model():
    adapter = create_adapter()
    model = adapter.build_model(valid_config())

    assert isinstance(model, AgronMamba)
    assert model.vocab_size == 100
    assert model.d_model == 16
    assert model.n_layers == 2


def test_build_model_with_defaults():
    adapter = create_adapter()
    model = adapter.build_model({
        "vocab_size": 100,
        "d_model": 16,
    })

    assert model.n_layers == 4
    assert len(model.layers) == 4


def test_validate_rejects_non_dictionary():
    with pytest.raises(ValueError, match="config must be a dictionary"):
        create_adapter().validate_config(None)


@pytest.mark.parametrize("key", ["vocab_size", "d_model"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "16", None])
def test_validate_rejects_invalid_required_dimensions(key, value):
    config = valid_config()
    config[key] = value

    with pytest.raises(ValueError, match=f"{key} must be a positive integer"):
        create_adapter().validate_config(config)


@pytest.mark.parametrize(
    "key",
    [
        "n_layers",
        "state_dimension",
        "expansion_factor",
        "convolution_kernel",
    ],
)
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "4", None])
def test_validate_rejects_invalid_integer_options(key, value):
    config = valid_config()
    config[key] = value

    with pytest.raises(ValueError, match=f"{key} must be a positive integer"):
        create_adapter().validate_config(config)


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"])
def test_validate_rejects_invalid_dt_rank(value):
    config = valid_config()
    config["dt_rank"] = value

    with pytest.raises(ValueError, match="dt_rank must be a positive integer"):
        create_adapter().validate_config(config)


@pytest.mark.parametrize("value", [-0.1, 1.0, 2.0, True, "0.2", None])
def test_validate_rejects_invalid_dropout(value):
    config = valid_config()
    config["dropout"] = value

    with pytest.raises(ValueError, match=r"dropout must be a number"):
        create_adapter().validate_config(config)


@pytest.mark.parametrize("value", [-1, 100, True, 1.5, "0"])
def test_validate_rejects_invalid_padding_index(value):
    config = valid_config()
    config["padding_idx"] = value

    with pytest.raises(ValueError, match="padding_idx must be within the vocabulary"):
        create_adapter().validate_config(config)


def test_validate_accepts_missing_optional_values():
    config = {
        "vocab_size": 100,
        "d_model": 16,
    }

    assert create_adapter().validate_config(config) is None


def test_validate_accepts_zero_dropout():
    config = valid_config()
    config["dropout"] = 0.0

    assert create_adapter().validate_config(config) is None


def test_validate_accepts_dropout_below_one():
    config = valid_config()
    config["dropout"] = 0.999

    assert create_adapter().validate_config(config) is None
