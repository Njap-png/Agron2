"""Centralized logging configuration for Agron 2.0."""

import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional, Union


DEFAULT_LOG_FORMAT = (
    "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_SECRET_PATTERNS = (
    re.compile(
        r"(?i)\\b(api[_-]?key|access[_-]?token|refresh[_-]?token|password|passwd|secret)\\b"
        r"(\\s*[:=]\\s*)(?:\"[^\"]*\"|'[^']*'|[^\\s,;]+)"
    ),
    re.compile(
        r"(?i)(\\bauthorization\\s*[:=]\\s*bearer\\s+)[A-Za-z0-9._~+/-]+=*"
    ),
)


class SecretRedactionFilter(logging.Filter):
    """Redact common credential assignments from formatted log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            message = "[unformattable log message]"

        for pattern in _SECRET_PATTERNS:
            if pattern.pattern.startswith("(?i)\\b"):
                message = pattern.sub(r"\\1\\2[REDACTED]", message)
            else:
                message = pattern.sub(r"\\1[REDACTED]", message)

        record.msg = message
        record.args = ()
        if record.exc_text:
            for pattern in _SECRET_PATTERNS:
                if pattern.pattern.startswith("(?i)\\b"):
                    record.exc_text = pattern.sub(
                        r"\\1\\2[REDACTED]", record.exc_text
                    )
                else:
                    record.exc_text = pattern.sub(
                        r"\\1[REDACTED]", record.exc_text
                    )
        return True

_MANAGED_HANDLER_ATTRIBUTE = "_agron_managed_handler"


def get_logger(name: str) -> logging.Logger:
    """Return a named Agron logger without configuring handlers."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Logger name must be a non-empty string.")

    return logging.getLogger(name.strip())


def configure_logging(
    level: Union[int, str] = logging.INFO,
    log_dir: Optional[Union[str, Path]] = None,
    filename: str = "agron.log",
    console: bool = True,
    file_logging: bool = True,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
    logger_name: str = "agron",
) -> logging.Logger:
    """Configure console and rotating file logging for Agron."""

    if isinstance(level, str):
        normalized_level = level.strip().upper()
        levels = logging.getLevelNamesMapping()

        if normalized_level not in levels:
            raise ValueError(f"Invalid logging level: {level}")

        level = levels[normalized_level]

    valid_levels = set(logging.getLevelNamesMapping().values())

    if (
        isinstance(level, bool)
        or not isinstance(level, int)
        or level not in valid_levels
    ):
        raise ValueError("Invalid logging level.")

    if not isinstance(console, bool) or not isinstance(file_logging, bool):
        raise TypeError("console and file_logging must be booleans.")

    if not console and not file_logging:
        raise ValueError("At least one logging handler must be enabled.")

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Log filename must be a non-empty string.")

    if Path(filename).name != filename or filename in {".", ".."}:
        raise ValueError("Log filename must not contain directory components.")

    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
        raise TypeError("max_bytes must be an integer.")

    if max_bytes <= 0:
        raise ValueError("max_bytes must be greater than zero.")

    if isinstance(backup_count, bool) or not isinstance(backup_count, int):
        raise TypeError("backup_count must be an integer.")

    if backup_count < 0:
        raise ValueError("backup_count cannot be negative.")

    if not isinstance(logger_name, str) or not logger_name.strip():
        raise ValueError("Logger name must be a non-empty string.")

    name = logger_name.strip()
    logger = logging.getLogger(name)

    formatter = logging.Formatter(
        DEFAULT_LOG_FORMAT,
        datefmt=DEFAULT_DATE_FORMAT,
    )

    new_handlers = []

    try:
        if console:
            console_handler = logging.StreamHandler()
            console_handler.setLevel(level)
            console_handler.setFormatter(formatter)
            console_handler.addFilter(SecretRedactionFilter())
            new_handlers.append(console_handler)

        if file_logging:
            directory = (
                Path(log_dir) if log_dir is not None else Path("logs")
            )
            directory.mkdir(parents=True, exist_ok=True)

            file_handler = RotatingFileHandler(
                directory / filename,
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
            )
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            file_handler.addFilter(SecretRedactionFilter())
            new_handlers.append(file_handler)

        for handler in new_handlers:
            setattr(handler, _MANAGED_HANDLER_ATTRIBUTE, True)

    except Exception:
        for handler in new_handlers:
            handler.close()
        raise

    old_handlers = [
        handler
        for handler in logger.handlers
        if getattr(handler, _MANAGED_HANDLER_ATTRIBUTE, False)
    ]

    for handler in old_handlers:
        logger.removeHandler(handler)
        handler.close()

    logger.setLevel(level)
    logger.propagate = False

    for handler in new_handlers:
        logger.addHandler(handler)

    return logger
