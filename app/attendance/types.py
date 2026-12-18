"""Phase 9 Attendance Engine — Types, States, and Event Enums.

Defines internal and public state enums, audit event categories, reason codes,
and re-exports core biometric identity types.
"""

from __future__ import annotations

from app.core.types import (
    AttendanceEventType,
    AttendanceMode,
    AttendanceReasonCode,
    AttendanceSessionState,
    AttendanceStatus,
    StudentAttendanceState,
    StudentId,
    TrackId,
)

__all__ = [
    "AttendanceEventType",
    "AttendanceMode",
    "AttendanceReasonCode",
    "AttendanceSessionState",
    "AttendanceStatus",
    "StudentAttendanceState",
    "StudentId",
    "TrackId",
]
