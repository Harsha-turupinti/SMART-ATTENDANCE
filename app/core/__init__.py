"""Core module — interfaces, contracts, types, state machine, and exceptions."""

from app.core.types import (
    PersonState,
    AttendanceStatus,
    AttendanceMode,
    LivenessState,
    DeviceType,
    DetectionClass,
    RecognitionState,
)
from app.core.exceptions import (
    SmartAttendanceError,
    ConfigurationError,
    ProviderError,
    PipelineError,
    InvalidStateTransition,
    ModelLoadError,
    CameraError,
)

__all__ = [
    "PersonState",
    "AttendanceStatus",
    "AttendanceMode",
    "LivenessState",
    "DeviceType",
    "DetectionClass",
    "RecognitionState",
    "SmartAttendanceError",
    "ConfigurationError",
    "ProviderError",
    "PipelineError",
    "InvalidStateTransition",
    "ModelLoadError",
    "CameraError",
]
