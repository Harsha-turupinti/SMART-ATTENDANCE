"""Phase 9 Attendance Engine Package.

Provides production-grade, stateful, and deterministic attendance decision engines
for one-click and continuous automated classroom attendance sessions.
"""

from __future__ import annotations

from app.attendance.engine import ProductionAttendanceEngine
from app.attendance.policy import AttendancePolicy
from app.attendance.record import StudentSessionRecord
from app.attendance.session import AttendanceSession
from app.attendance.state_machine import (
    SessionLifecycleStateMachine,
    StudentAttendanceStateMachine,
)
from app.attendance.types import (
    AttendanceEventType,
    AttendanceMode,
    AttendanceReasonCode,
    AttendanceSessionState,
    AttendanceStatus,
    StudentAttendanceState,
)
from app.attendance.visualization import AttendanceVisualizer
from app.factory.registry import ProviderRegistry

# Register Phase 9 ProductionAttendanceEngine in ProviderRegistry
ProviderRegistry.register("attendance", "production", ProductionAttendanceEngine)
ProviderRegistry.register("attendance", "stateful", ProductionAttendanceEngine)
ProviderRegistry.register("attendance", "phase9", ProductionAttendanceEngine)

__all__ = [
    "AttendanceEventType",
    "AttendanceMode",
    "AttendancePolicy",
    "AttendanceReasonCode",
    "AttendanceSession",
    "AttendanceSessionState",
    "AttendanceStatus",
    "AttendanceVisualizer",
    "ProductionAttendanceEngine",
    "SessionLifecycleStateMachine",
    "StudentAttendanceState",
    "StudentAttendanceStateMachine",
    "StudentSessionRecord",
]
