import json
import logging

import pytest

from core.config import AgronConfig


VALID_CONFIG = {
    "model_name": "Agron-2.0",
    "architecture": "decoder_transformer",
    "vocab_size": 128,
    "context_length": 32,
    "d_model": 32,
    "n_layers": 2,
    "n_heads": 4,
    "d_ff": 64,
}


def test_successful_configuration_load_is_logged(tmp_path, caplog):
    config_file = tmp_path / "valid_config.json"
    config_file.write_text(json.dumps(VALID_CONFIG), encoding="utf-8")

    with caplog.at_level(logging.INFO, logger="agron.core.config"):
        config = AgronConfig(str(config_file))

    assert config.model_name == "Agron-2.0"
    assert any(
        "loaded successfully" in record.message
        for record in caplog.records
    )


def test_missing_configuration_file_is_logged(tmp_path, caplog):
    missing_file = tmp_path / "missing.json"

    with caplog.at_level(logging.ERROR, logger="agron.core.config"):
        with pytest.raises(FileNotFoundError):
            AgronConfig(str(missing_file))

    assert any(
        "Configuration file not found" in record.message
        for record in caplog.records
    )


def test_invalid_configuration_is_logged(tmp_path, caplog):
    invalid_config = dict(VALID_CONFIG)
    invalid_config["d_model"] = 30

    config_file = tmp_path / "invalid_config.json"
    config_file.write_text(
        json.dumps(invalid_config),
        encoding="utf-8",
    )

    with caplog.at_level(logging.ERROR, logger="agron.core.config"):
        with pytest.raises(ValueError, match="divisible"):
            AgronConfig(str(config_file))

    assert any(
        "Configuration validation failed" in record.message
        for record in caplog.records
    )


def test_malformed_json_is_logged(tmp_path, caplog):
    config_file = tmp_path / "malformed.json"
    config_file.write_text("{invalid json", encoding="utf-8")

    with caplog.at_level(logging.ERROR, logger="agron.core.config"):
        with pytest.raises(json.JSONDecodeError):
            AgronConfig(str(config_file))

    assert any(
        "Failed to read configuration file" in record.message
        for record in caplog.records
    )
