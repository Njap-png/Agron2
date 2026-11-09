"""Custom exception hierarchy for Agron 2.0."""


class AgronError(Exception):
    """Base exception for Agron-specific errors."""


class ConfigurationError(AgronError):
    """Raised when Agron configuration is invalid."""


class ArchitectureError(AgronError):
    """Raised when an architecture cannot be configured or executed."""


class TrainingError(AgronError):
    """Raised when a training operation fails."""


class DataError(AgronError):
    """Raised when data is invalid or cannot be processed."""


class CheckpointError(AgronError):
    """Raised when a checkpoint cannot be saved, loaded, or validated."""
