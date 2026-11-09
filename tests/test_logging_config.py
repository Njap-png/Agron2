import logging

import pytest

from core.monitoring.logging_config import (
    configure_logging,
    get_logger,
)


def test_get_logger_returns_named_logger():
    logger = get_logger("agron.tests.basic")
    assert isinstance(logger, logging.Logger)
    assert logger.name == "agron.tests.basic"


@pytest.mark.parametrize("name", ["", " ", None, 123])
def test_get_logger_rejects_invalid_names(name):
    with pytest.raises(ValueError):
        get_logger(name)


def test_configure_logging_creates_console_handler(tmp_path):
    logger = configure_logging(
        logger_name="agron.tests.console",
        console=True,
        file_logging=False,
    )

    assert len(logger.handlers) == 1
    assert isinstance(logger.handlers[0], logging.StreamHandler)


def test_configure_logging_writes_to_file(tmp_path):
    logger = configure_logging(
        logger_name="agron.tests.file",
        log_dir=tmp_path,
        filename="test.log",
        console=False,
        file_logging=True,
    )

    logger.info("Agron file logging test")

    for handler in logger.handlers:
        handler.flush()

    log_file = tmp_path / "test.log"

    assert log_file.exists()
    assert "Agron file logging test" in log_file.read_text(
        encoding="utf-8"
    )


def test_configure_logging_uses_rotating_file_handler(tmp_path):
    from logging.handlers import RotatingFileHandler

    logger = configure_logging(
        logger_name="agron.tests.rotation",
        log_dir=tmp_path,
        console=False,
        file_logging=True,
    )

    assert any(
        isinstance(handler, RotatingFileHandler)
        for handler in logger.handlers
    )


def test_repeated_configuration_does_not_duplicate_handlers(tmp_path):
    logger = configure_logging(
        logger_name="agron.tests.repeat",
        log_dir=tmp_path,
    )

    first_count = len(logger.handlers)

    configure_logging(
        logger_name="agron.tests.repeat",
        log_dir=tmp_path,
    )

    assert len(logger.handlers) == first_count


def test_reconfiguration_replaces_managed_handlers(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    logger = configure_logging(
        logger_name="agron.tests.reconfigure",
        level="INFO",
        log_dir=first_dir,
        filename="first.log",
        console=False,
        file_logging=True,
    )

    old_handler = logger.handlers[0]

    configure_logging(
        logger_name="agron.tests.reconfigure",
        level="DEBUG",
        log_dir=second_dir,
        filename="second.log",
        console=True,
        file_logging=True,
    )

    assert old_handler not in logger.handlers
    assert old_handler.stream is None
    assert logger.level == logging.DEBUG
    assert len(logger.handlers) == 2
    assert (second_dir / "second.log").exists()


def test_external_handlers_are_preserved(tmp_path):
    logger = logging.getLogger("agron.tests.external")
    external_handler = logging.NullHandler()
    logger.addHandler(external_handler)

    try:
        configure_logging(
            logger_name="agron.tests.external",
            log_dir=tmp_path,
            console=False,
            file_logging=True,
        )

        assert external_handler in logger.handlers

    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()


def test_root_logger_is_not_modified(tmp_path):
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    original_level = root.level

    configure_logging(
        logger_name="agron.tests.root_isolation",
        log_dir=tmp_path,
    )

    assert root.handlers == original_handlers
    assert root.level == original_level


@pytest.mark.parametrize(
    "kwargs",
    [
        {"level": "INVALID"},
        {"level": -1},
        {"level": True},
        {"console": False, "file_logging": False},
        {"filename": ""},
        {"filename": "../outside.log"},
        {"max_bytes": 0},
        {"max_bytes": True},
        {"backup_count": -1},
        {"backup_count": True},
        {"logger_name": ""},
    ],
)
def test_configure_logging_rejects_invalid_configuration(
    tmp_path,
    kwargs,
):
    options = {
        "logger_name": "agron.tests.invalid",
        "log_dir": tmp_path,
    }
    options.update(kwargs)

    with pytest.raises((ValueError, TypeError)):
        configure_logging(**options)


def test_configure_logging_rejects_invalid_handler_types(tmp_path):
    with pytest.raises(TypeError):
        configure_logging(
            logger_name="agron.tests.invalid_types",
            log_dir=tmp_path,
            console=1,
        )
