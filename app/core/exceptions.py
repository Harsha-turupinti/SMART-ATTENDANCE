"""Custom exception hierarchy for the Smart Attendance System.

All exceptions inherit from ``SmartAttendanceError`` so callers can catch
the entire tree with a single except clause when appropriate.
"""

from __future__ import annotations


class SmartAttendanceError(Exception):
    """Base exception for all Smart Attendance errors."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class ConfigurationError(SmartAttendanceError):
    """Raised when configuration is invalid or cannot be loaded."""


class ConfigFileNotFoundError(ConfigurationError):
    """Raised when a required configuration file does not exist."""


class ConfigValidationError(ConfigurationError):
    """Raised when configuration values fail Pydantic validation."""


# ---------------------------------------------------------------------------
# Providers & Models
# ---------------------------------------------------------------------------

class ProviderError(SmartAttendanceError):
    """Base for provider-related errors."""


class ProviderNotFoundError(ProviderError):
    """Raised when a requested provider name is not registered."""


class ProviderInitError(ProviderError):
    """Raised when a provider fails to initialize."""


class ModelLoadError(ProviderError):
    """Raised when an AI model fails to load."""


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class PipelineError(SmartAttendanceError):
    """Raised when the processing pipeline encounters a fatal error."""


class PipelineNotInitializedError(PipelineError):
    """Raised when pipeline methods are called before initialization."""


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

class CameraError(SmartAttendanceError):
    """Base for camera-related errors."""


class CameraConnectionError(CameraError):
    """Raised when a camera cannot be opened or is disconnected."""


class CameraReadError(CameraError):
    """Raised when a frame cannot be read from the camera."""


# ---------------------------------------------------------------------------
# State Machine
# ---------------------------------------------------------------------------

class InvalidStateTransition(SmartAttendanceError):
    """Raised when a state transition is not permitted.

    Attributes:
        current_state: The state the entity is currently in.
        target_state: The state that was requested.
    """

    def __init__(
        self,
        current_state: str,
        target_state: str,
        message: str | None = None,
    ) -> None:
        self.current_state = current_state
        self.target_state = target_state
        msg = message or (
            f"Invalid state transition: {current_state} → {target_state}"
        )
        super().__init__(msg)


# ---------------------------------------------------------------------------
# Evidence & Attendance
# ---------------------------------------------------------------------------

class EvidenceError(SmartAttendanceError):
    """Raised when evidence aggregation encounters an error."""


class AttendanceError(SmartAttendanceError):
    """Raised when the attendance engine encounters an error."""
