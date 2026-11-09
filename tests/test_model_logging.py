import logging

import pytest

from core.config import AgronConfig
from core.model import AgronModel


def test_successful_model_initialization_is_logged(caplog):
    config = AgronConfig()

    with caplog.at_level(logging.INFO, logger="agron.core.model"):
        model = AgronModel(config)

    assert model.get_architecture_name() == config.architecture
    assert any(
        "initialized successfully" in record.message
        for record in caplog.records
    )


def test_model_build_failure_is_logged_and_reraised(caplog):
    config = dict(AgronConfig().settings)
    config["architecture"] = "unknown_test_architecture"

    with caplog.at_level(logging.ERROR, logger="agron.core.model"):
        with pytest.raises(Exception) as exc_info:
            AgronModel(config)

    assert exc_info.value is not None
    assert any(
        "Failed to build Agron architecture" in record.message
        for record in caplog.records
    )
    assert any(
        record.exc_info is not None
        for record in caplog.records
    )
