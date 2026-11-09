import pytest

from core.monitoring.exceptions import (
    AgronError,
    ArchitectureError,
    CheckpointError,
    ConfigurationError,
    DataError,
    TrainingError,
)


@pytest.mark.parametrize(
    "exception_class",
    [
        ConfigurationError,
        ArchitectureError,
        TrainingError,
        DataError,
        CheckpointError,
    ],
)
def test_custom_exceptions_inherit_from_agron_error(exception_class):
    assert issubclass(exception_class, AgronError)
    assert issubclass(exception_class, Exception)


def test_agron_error_can_be_caught_as_base_exception():
    with pytest.raises(AgronError, match="Configuration failed"):
        raise ConfigurationError("Configuration failed")


def test_custom_exception_preserves_error_message():
    error = TrainingError("Training operation failed")

    assert str(error) == "Training operation failed"


def test_custom_exception_supports_exception_chaining():
    original = ValueError("Invalid training value")

    try:
        raise TrainingError("Training failed") from original
    except TrainingError as error:
        assert error.__cause__ is original
