import json

import pytest

from core.config import AgronConfig


def valid_settings():
    return {
        "model_name": "Agron-Test",
        "architecture": "decoder_transformer",
        "vocab_size": 8192,
        "context_length": 512,
        "d_model": 384,
        "n_layers": 4,
        "n_heads": 6,
        "d_ff": 1536,
        "dropout": 0.1,
        "training": {
            "learning_rate": 0.0003
        }
    }


def write_config(tmp_path, settings):
    path = tmp_path / "test_config.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    return path


def test_valid_configuration_loads(tmp_path):
    path = write_config(tmp_path, valid_settings())
    config = AgronConfig(str(path))

    assert config.model_name == "Agron-Test"
    assert config.vocab_size == 8192
    assert config.d_model == 384


def test_missing_file_raises_error(tmp_path):
    path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        AgronConfig(str(path))


def test_missing_required_setting_is_rejected(tmp_path):
    settings = valid_settings()
    del settings["vocab_size"]
    path = write_config(tmp_path, settings)

    with pytest.raises(ValueError, match="vocab_size"):
        AgronConfig(str(path))


def test_invalid_attention_dimensions_are_rejected(tmp_path):
    settings = valid_settings()
    settings["d_model"] = 385
    path = write_config(tmp_path, settings)

    with pytest.raises(ValueError, match="divisible"):
        AgronConfig(str(path))


@pytest.mark.parametrize(
    "setting",
    ["vocab_size", "context_length", "d_model", "n_layers", "n_heads", "d_ff"]
)
def test_non_positive_dimensions_are_rejected(tmp_path, setting):
    settings = valid_settings()
    settings[setting] = -1
    path = write_config(tmp_path, settings)

    with pytest.raises(ValueError):
        AgronConfig(str(path))


def test_get_returns_value_and_default(tmp_path):
    path = write_config(tmp_path, valid_settings())
    config = AgronConfig(str(path))

    assert config.get("d_model") == 384
    assert config.get("unknown_setting", "fallback") == "fallback"


def test_attribute_access_for_unknown_setting_raises(tmp_path):
    path = write_config(tmp_path, valid_settings())
    config = AgronConfig(str(path))

    with pytest.raises(AttributeError):
        _ = config.unknown_setting


def test_display_prints_configuration(tmp_path, capsys):
    path = write_config(tmp_path, valid_settings())
    config = AgronConfig(str(path))

    config.display()
    output = capsys.readouterr().out

    assert "AGRON 2.0 CONFIGURATION" in output
    assert "Agron-Test" in output
    assert "d_model: 384" in output


def test_non_object_configuration_is_rejected(tmp_path):
    path = tmp_path / "list_config.json"
    path.write_text('["not", "an", "object"]', encoding="utf-8")

    with pytest.raises(ValueError, match="JSON object"):
        AgronConfig(str(path))


@pytest.mark.parametrize("value", [True, 384.0, "384"])
def test_dimensions_must_be_integers(tmp_path, value):
    settings = valid_settings()
    settings["d_model"] = value
    path = write_config(tmp_path, settings)

    with pytest.raises(ValueError, match="integer"):
        AgronConfig(str(path))


@pytest.mark.parametrize("value", [-0.1, 1.0, 2.0])
def test_dropout_must_be_in_valid_range(tmp_path, value):
    settings = valid_settings()
    settings["dropout"] = value
    path = write_config(tmp_path, settings)

    with pytest.raises(ValueError, match="dropout"):
        AgronConfig(str(path))


def test_training_section_must_be_an_object(tmp_path):
    settings = valid_settings()
    settings["training"] = ["invalid"]
    path = write_config(tmp_path, settings)

    with pytest.raises(ValueError, match="training"):
        AgronConfig(str(path))
