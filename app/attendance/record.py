"""Phase 9 Attendance Engine — Student Attendance Record Domain Model.

Maintains mutable, thread-safe, student-centric attendance records within a session.
Enforces: ONE SESSION + ONE STUDENT = ONE CANONICAL ATTENDANCE RECORD.
"""

from __future__ import annotations

from datetime import datetime, timezone
import threading
from typing import Optional

from app.core.contracts import (
    AttendanceEvent,
    AttendanceRecord as AttendanceRecordContract,
    AttendanceSessionSummary,
    Evidence,
)
from app.core.types import (
    AttendanceEventType,
    AttendanceReasonCode,
    AttendanceSessionState,
    AttendanceStatus,
    StudentAttendanceState,
    StudentId,
    TrackId,
)


class StudentSessionRecord:
    """Thread-safe, stateful attendance tracking for a single student in a session."""

    @classmethod
    def create(
        cls,
        student_id: StudentId,
        student_name: Optional[str] = None,
        session_id: str = "default_session",
        now: Optional[datetime] = None,
    ) -> StudentSessionRecord:
        """Convenience factory to create a StudentSessionRecord."""
        return cls(
            session_id=session_id,
            student_id=student_id,
            student_name=student_name,
            now=now,
        )

    @property
    def is_present(self) -> bool:
        """Return True if student is currently in PRESENT state."""
        return self.state == StudentAttendanceState.PRESENT

    def __init__(
        self,
        session_id: str,
        student_id: StudentId,
        student_name: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> None:
        self.session_id = session_id
        self.student_id = student_id
        self.student_name = student_name
        self._lock = threading.RLock()

        timestamp = now or datetime.now(timezone.utc)
        self.created_at = timestamp
        self.updated_at = timestamp

        self.state = StudentAttendanceState.SESSION_NOT_STARTED
        self.status = AttendanceStatus.UNKNOWN

        # Timestamps
        self.first_observed_at: Optional[datetime] = None
        self.last_observed_at: Optional[datetime] = None
        self.first_verified_at: Optional[datetime] = None
        self.last_verified_at: Optional[datetime] = None
        self.arrival_time: Optional[datetime] = None
        self.departure_time: Optional[datetime] = None

        # Evidence accumulation
        self.valid_observation_count: int = 0
        self.total_observed_duration: float = 0.0
        self.last_observation_timestamp: Optional[datetime] = None

        # Track associations (handles track ID changes across occlusions)
        self.associated_track_ids: list[TrackId] = []
        self.latest_track_id: Optional[TrackId] = None

        # Latest signal scores
        self.confidence_score: float = 0.0
        self.identity_consistency: float = 1.0
        self.liveness_status: str = "unknown"
        self.last_evidence: Optional[Evidence] = None

        # Audit and explainability
        self.reason_codes: list[AttendanceReasonCode] = []
        self.history_events: list[AttendanceEvent] = []

    def associate_track(self, track_id: TrackId) -> bool:
        """Associate a visual track ID with this student.

        Returns:
            True if this is a newly associated track ID.
        """
        with self._lock:
            self.latest_track_id = track_id
            if track_id not in self.associated_track_ids:
                self.associated_track_ids.append(track_id)
                return True
            return False

    def record_evidence_observation(
        self,
        evidence: Evidence,
        now: datetime,
        is_independent_sample: bool = True,
    ) -> None:
        """Record an incoming Phase 8 evidence evaluation.

        Args:
            evidence: Verified or evaluating evidence from Phase 8.
            now: Current frame wall-clock timestamp.
            is_independent_sample: Whether this observation is temporally spaced
                to prevent burst frame count inflation.
        """
        with self._lock:
            self.updated_at = now
            self.last_observed_at = now
            self.last_evidence = evidence
            self.confidence_score = evidence.overall_score
            self.identity_consistency = evidence.identity_consistency
            self.liveness_status = evidence.passive_pad_state.value

            if self.first_observed_at is None:
                self.first_observed_at = now

            if evidence.student_name and not self.student_name:
                self.student_name = evidence.student_name

            if evidence.track_id is not None:
                self.associate_track(evidence.track_id)

            # If evidence is attendance-eligible, accumulate verification metrics
            if evidence.attendance_eligible:
                if self.first_verified_at is None:
                    self.first_verified_at = now
                self.last_verified_at = now

                if is_independent_sample:
                    self.valid_observation_count += 1

                if self.first_verified_at and self.last_verified_at:
                    self.total_observed_duration = max(
                        0.0,
                        (self.last_verified_at - self.first_verified_at).total_seconds(),
                    )

    def transition_state(
        self,
        new_state: StudentAttendanceState,
        new_status: AttendanceStatus,
        event_type: AttendanceEventType,
        reason_codes: list[AttendanceReasonCode],
        now: datetime,
        evidence: Optional[Evidence] = None,
    ) -> AttendanceEvent:
        """Execute a state transition and emit a structured AttendanceEvent."""
        with self._lock:
            prev_state = self.state
            self.state = new_state
            self.status = new_status
            self.reason_codes = reason_codes
            self.updated_at = now

            # Record domain milestone timestamps
            if new_state == StudentAttendanceState.PRESENT and self.arrival_time is None:
                self.arrival_time = now
                self.departure_time = None
            elif new_state == StudentAttendanceState.LEFT and self.departure_time is None:
                self.departure_time = now
            elif new_state == StudentAttendanceState.PRESENT and self.departure_time is not None:
                # Student returned
                self.departure_time = None

            event = AttendanceEvent(
                student_id=self.student_id,
                status=self.status,
                evidence=evidence or self.last_evidence,
                track_id=self.latest_track_id,
                timestamp=now,
                session_id=self.session_id,
                student_name=self.student_name,
                event_type=event_type,
                previous_state=prev_state,
                new_state=new_state,
                reason_codes=reason_codes,
                arrival_time=self.arrival_time,
                departure_time=self.departure_time,
            )
            self.history_events.append(event)
            return event

    def to_contract(self) -> AttendanceRecordContract:
        """Export an immutable, validated AttendanceRecord data contract."""
        with self._lock:
            return AttendanceRecordContract(
                session_id=self.session_id,
                student_id=self.student_id,
                student_name=self.student_name,
                status=self.status,
                state=self.state,
                first_verified_at=self.first_verified_at,
                last_verified_at=self.last_verified_at,
                arrival_time=self.arrival_time,
                departure_time=self.departure_time,
                total_observed_duration=round(self.total_observed_duration, 2),
                valid_observation_count=self.valid_observation_count,
                associated_track_ids=list(self.associated_track_ids),
                liveness_status=self.liveness_status,
                confidence_score=round(self.confidence_score, 4),
                reason_codes=[rc.value for rc in self.reason_codes],
                created_at=self.created_at,
                updated_at=self.updated_at,
            )
