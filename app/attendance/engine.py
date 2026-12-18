"""Phase 9 Attendance Engine — Production Attendance Engine.

Implements the ProductionAttendanceEngine satisfying the AttendanceEngine interface.
Coordinates attendance policies, active sessions, deterministic state transitions,
duplicate prevention, and temporal tick events.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import threading
import time
from typing import Optional

from app.config.schema import AttendanceConfig
from app.core.contracts import (
    AttendanceEvent,
    AttendanceRecord as AttendanceRecordContract,
    AttendanceSessionSummary,
    Evidence,
)
from app.core.interfaces import AttendanceEngine
from app.core.types import (
    AttendanceMode,
    AttendanceStatus,
    StudentAttendanceState,
    StudentId,
)
from app.attendance.policy import AttendancePolicy
from app.attendance.session import AttendanceSession

logger = logging.getLogger(__name__)


class ProductionAttendanceEngine(AttendanceEngine):
    """Stateful, real-time Production Attendance Decision Engine.

    Consumes Phase 8 Evidence objects, maintains student-centric temporal state,
    and produces deterministic AttendanceEvent decisions.
    """

    def __init__(
        self,
        config: Optional[AttendanceConfig] = None,
        policy: Optional[AttendancePolicy] = None,
    ) -> None:
        self.policy = policy or AttendancePolicy(config)
        self._lock = threading.RLock()
        self._active_session: Optional[AttendanceSession] = None
        self._session_counter: int = 0
        self._is_initialized: bool = False

    def initialize(self) -> None:
        """Initialize the engine and launch the default attendance session."""
        with self._lock:
            self._session_counter += 1
            session_id = f"session_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{self._session_counter}"
            self._active_session = AttendanceSession(
                session_id=session_id,
                policy=self.policy,
                mode=self.policy.mode,
            )
            self._active_session.start()
            self._is_initialized = True

            logger.info(
                "ProductionAttendanceEngine initialized (session=%s, mode=%s, policy_v=%s)",
                session_id,
                self.policy.mode.value,
                self.policy.policy_version,
            )

    def shutdown(self) -> None:
        """End the active session and release engine resources."""
        with self._lock:
            if self._active_session is not None:
                self._active_session.finalize()
            self._is_initialized = False
            logger.info("ProductionAttendanceEngine shut down successfully")

    def reset(self) -> None:
        """Reset and restart a fresh attendance session."""
        with self._lock:
            if self._active_session is not None:
                self._active_session.finalize()
            self.initialize()

    def start_session(
        self,
        session_id: Optional[str] = None,
        mode: Optional[AttendanceMode] = None,
    ) -> str:
        """Explicitly create and start a new attendance session."""
        with self._lock:
            if self._active_session is not None:
                self._active_session.finalize()

            self._session_counter += 1
            sid = session_id or f"session_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{self._session_counter}"
            self._active_session = AttendanceSession(
                session_id=sid,
                policy=self.policy,
                mode=mode or self.policy.mode,
            )
            self._active_session.start()
            return sid

    def pause_session(self) -> None:
        """Pause the current attendance session."""
        with self._lock:
            if self._active_session is not None:
                self._active_session.pause()

    def resume_session(self) -> None:
        """Resume the paused attendance session."""
        with self._lock:
            if self._active_session is not None:
                self._active_session.resume()

    def finalize_session(self) -> AttendanceSessionSummary:
        """Finalize the active attendance session and return a comprehensive summary."""
        with self._lock:
            if self._active_session is None:
                raise ValueError("No active session to finalize")
            return self._active_session.finalize()

    def process_evidence(self, evidence: Evidence) -> Optional[AttendanceEvent]:
        """Evaluate fused Phase 8 evidence and emit attendance events on state transitions.

        Execution is thread-safe and sub-millisecond.

        Args:
            evidence: Complete Phase 8 Evidence contract.

        Returns:
            AttendanceEvent if a state transition occurred, otherwise None.
        """
        with self._lock:
            if not self._is_initialized or self._active_session is None:
                return None

            return self._active_session.process_evidence(evidence)

    def tick(self, timestamp: Optional[datetime] = None) -> list[AttendanceEvent]:
        """Periodic lifecycle evaluation.

        Called each frame to process disappearance grace periods, departure timeouts,
        and one-click observation window expirations.
        """
        with self._lock:
            if not self._is_initialized or self._active_session is None:
                return []

            return self._active_session.tick(now=timestamp)

    def get_session_results(self) -> list[AttendanceEvent]:
        """Return all historical attendance events for the current active session."""
        with self._lock:
            if self._active_session is None:
                return []
            return self._active_session.get_events()

    def get_all_records(self) -> dict[StudentId, AttendanceRecordContract]:
        """Return canonical attendance records for all students observed in this session."""
        with self._lock:
            if self._active_session is None:
                return {}
            return self._active_session.get_records()

    def get_student_record(self, student_id: StudentId) -> Optional[AttendanceRecordContract]:
        """Retrieve canonical record for a specific student."""
        with self._lock:
            if self._active_session is None:
                return None
            return self._active_session.get_student_record(student_id)

    @property
    def active_session_id(self) -> Optional[str]:
        """Return the active session identifier."""
        with self._lock:
            return self._active_session.session_id if self._active_session else None
