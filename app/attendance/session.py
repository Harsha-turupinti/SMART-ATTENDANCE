"""Phase 9 Attendance Engine — Attendance Session Container.

Manages the lifecycle, student records, duplicate prevention, and temporal tick
evaluations for a single classroom attendance session.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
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
    AttendanceMode,
    AttendanceReasonCode,
    AttendanceSessionState,
    AttendanceStatus,
    StudentAttendanceState,
    StudentId,
    TrackId,
)
from app.attendance.policy import AttendancePolicy
from app.attendance.record import StudentSessionRecord
from app.attendance.state_machine import (
    SessionLifecycleStateMachine,
    StudentAttendanceStateMachine,
)

logger = logging.getLogger(__name__)


class AttendanceSession:
    """Thread-safe session container managing attendance records and events."""

    def __init__(
        self,
        session_id: str,
        policy: AttendancePolicy,
        mode: Optional[AttendanceMode] = None,
        now: Optional[datetime] = None,
    ) -> None:
        self.session_id = session_id
        self.policy = policy
        self.mode = mode or policy.mode

        self._lock = threading.RLock()
        timestamp = now or datetime.now(timezone.utc)
        self.started_at: datetime = timestamp
        self.ended_at: Optional[datetime] = None
        self.state: AttendanceSessionState = AttendanceSessionState.IDLE

        # Primary student storage: student_id -> StudentSessionRecord
        # Guaranteed: Exactly one canonical record per student
        self._student_records: dict[StudentId, StudentSessionRecord] = {}

        # Visual track ID to student ID mapping (handles re-identification across lost tracks)
        self._track_to_student: dict[TrackId, StudentId] = {}

        # Audit event trail
        self._events: list[AttendanceEvent] = []

    def start(self, now: Optional[datetime] = None) -> None:
        """Start the attendance session."""
        timestamp = now or datetime.now(timezone.utc)
        with self._lock:
            if not SessionLifecycleStateMachine.can_transition(self.state, AttendanceSessionState.ACTIVE):
                raise ValueError(f"Cannot start session from state {self.state}")

            self.state = AttendanceSessionState.ACTIVE
            self.started_at = timestamp

            event = AttendanceEvent(
                status=AttendanceStatus.UNKNOWN,
                timestamp=timestamp,
                session_id=self.session_id,
                event_type=AttendanceEventType.SESSION_STARTED,
                previous_state=StudentAttendanceState.SESSION_NOT_STARTED,
                new_state=StudentAttendanceState.SESSION_NOT_STARTED,
                reason_codes=[],
                policy_version=self.policy.policy_version,
            )
            self._events.append(event)
            logger.info("AttendanceSession %s started (mode=%s)", self.session_id, self.mode.value)

    def process_evidence(
        self,
        evidence: Evidence,
        now: Optional[datetime] = None,
    ) -> Optional[AttendanceEvent]:
        """Process fused biometric evidence for a track/student.

        Args:
            evidence: Evidence output from Phase 8 Evidence Fusion.
            now: Current timestamp.

        Returns:
            An AttendanceEvent if a state transition occurred, otherwise None.
        """
        timestamp = now or evidence.timestamp or datetime.now(timezone.utc)

        with self._lock:
            # Drop incoming evidence if session is not active
            if self.state != AttendanceSessionState.ACTIVE:
                return None

            student_id = evidence.student_id
            track_id = evidence.track_id

            # If student_id is missing from evidence, check if track was previously mapped
            if student_id is None and track_id in self._track_to_student:
                student_id = self._track_to_student[track_id]

            # If still None, cannot associate with a registered student
            if student_id is None:
                return None

            # Retrieve or initialize canonical student record (ONE STUDENT = ONE RECORD)
            if student_id not in self._student_records:
                self._student_records[student_id] = StudentSessionRecord(
                    session_id=self.session_id,
                    student_id=student_id,
                    student_name=evidence.student_name,
                    now=timestamp,
                )

            record = self._student_records[student_id]

            # Update track mapping
            if track_id is not None:
                self._track_to_student[track_id] = student_id
                is_new_track = record.associate_track(track_id)
                if is_new_track and len(record.associated_track_ids) > 1:
                    logger.debug(
                        "Student %s re-associated with new visual track %s (previous: %s)",
                        student_id,
                        track_id,
                        record.associated_track_ids[:-1],
                    )

            # Evaluate state transition via deterministic state machine
            event = StudentAttendanceStateMachine.evaluate_evidence(
                record=record,
                evidence=evidence,
                policy=self.policy,
                now=timestamp,
            )

            if event is not None:
                self._events.append(event)
                logger.info(
                    "Attendance transition: Student [%s] -> %s (%s)",
                    student_id,
                    event.new_state.value,
                    event.event_type.value,
                )

            return event

    def tick(self, now: Optional[datetime] = None) -> list[AttendanceEvent]:
        """Periodic lifecycle evaluation.

        Evaluates absence grace periods, departure timeouts, and one-click session expiration.
        """
        timestamp = now or datetime.now(timezone.utc)
        generated_events: list[AttendanceEvent] = []

        with self._lock:
            if self.state != AttendanceSessionState.ACTIVE:
                return []

            # 1. One-Click Mode Window Expiration Check
            if self.mode == AttendanceMode.QUICK and self.policy.is_one_click_expired(self.started_at, timestamp):
                if self.policy.one_click_auto_finalize:
                    logger.info("One-click attendance window expired; auto-finalizing session %s", self.session_id)
                    self.finalize(now=timestamp)
                    return list(self._events)

            # 2. Evaluate Continuous Mode Timeouts (Temporary Unobserved / Departure)
            for record in self._student_records.values():
                event = StudentAttendanceStateMachine.evaluate_timeouts(
                    record=record,
                    policy=self.policy,
                    now=timestamp,
                )
                if event is not None:
                    self._events.append(event)
                    generated_events.append(event)
                    logger.info(
                        "Timeout transition: Student [%s] -> %s (%s)",
                        record.student_id,
                        event.new_state.value,
                        event.event_type.value,
                    )

            return generated_events

    def pause(self, now: Optional[datetime] = None) -> None:
        """Pause the current active session."""
        timestamp = now or datetime.now(timezone.utc)
        with self._lock:
            if not SessionLifecycleStateMachine.can_transition(self.state, AttendanceSessionState.PAUSED):
                raise ValueError(f"Cannot pause session from state {self.state}")

            self.state = AttendanceSessionState.PAUSED
            event = AttendanceEvent(
                status=AttendanceStatus.UNKNOWN,
                timestamp=timestamp,
                session_id=self.session_id,
                event_type=AttendanceEventType.SESSION_PAUSED,
                previous_state=StudentAttendanceState.SESSION_NOT_STARTED,
                new_state=StudentAttendanceState.SESSION_NOT_STARTED,
                reason_codes=[],
                policy_version=self.policy.policy_version,
            )
            self._events.append(event)
            logger.info("AttendanceSession %s paused", self.session_id)

    def resume(self, now: Optional[datetime] = None) -> None:
        """Resume the paused session."""
        timestamp = now or datetime.now(timezone.utc)
        with self._lock:
            if not SessionLifecycleStateMachine.can_transition(self.state, AttendanceSessionState.ACTIVE):
                raise ValueError(f"Cannot resume session from state {self.state}")

            self.state = AttendanceSessionState.ACTIVE
            event = AttendanceEvent(
                status=AttendanceStatus.UNKNOWN,
                timestamp=timestamp,
                session_id=self.session_id,
                event_type=AttendanceEventType.SESSION_RESUMED,
                previous_state=StudentAttendanceState.SESSION_NOT_STARTED,
                new_state=StudentAttendanceState.SESSION_NOT_STARTED,
                reason_codes=[],
                policy_version=self.policy.policy_version,
            )
            self._events.append(event)
            logger.info("AttendanceSession %s resumed", self.session_id)

    def finalize(self, now: Optional[datetime] = None) -> AttendanceSessionSummary:
        """Finalize the attendance session and produce an immutable report."""
        timestamp = now or datetime.now(timezone.utc)
        with self._lock:
            if self.state == AttendanceSessionState.FINALIZED:
                # Already finalized, return current summary
                return self._generate_summary(timestamp)

            self.state = AttendanceSessionState.FINALIZED
            self.ended_at = timestamp

            # Finalize student states
            for record in self._student_records.values():
                # If student was TEMPORARILY_UNOBSERVED when session closed, finalize as PRESENT
                if record.state == StudentAttendanceState.TEMPORARILY_UNOBSERVED:
                    record.transition_state(
                        new_state=StudentAttendanceState.PRESENT,
                        new_status=AttendanceStatus.PRESENT,
                        event_type=AttendanceEventType.STUDENT_PRESENT,
                        reason_codes=[AttendanceReasonCode.SESSION_FINALIZED_AUTO],
                        now=timestamp,
                    )
                record.state = StudentAttendanceState.FINALIZED

            event = AttendanceEvent(
                status=AttendanceStatus.UNKNOWN,
                timestamp=timestamp,
                session_id=self.session_id,
                event_type=AttendanceEventType.SESSION_FINALIZED,
                previous_state=StudentAttendanceState.FINALIZED,
                new_state=StudentAttendanceState.FINALIZED,
                reason_codes=[AttendanceReasonCode.SESSION_FINALIZED_MANUAL],
                policy_version=self.policy.policy_version,
            )
            self._events.append(event)

            logger.info(
                "AttendanceSession %s finalized (%d total records, %d events)",
                self.session_id,
                len(self._student_records),
                len(self._events),
            )

            return self._generate_summary(timestamp)

    def _generate_summary(self, now: datetime) -> AttendanceSessionSummary:
        """Construct immutable session summary."""
        end_time = self.ended_at or now
        duration = max(0.0, (end_time - self.started_at).total_seconds())

        present: list[StudentId] = []
        absent: list[StudentId] = []
        left: list[StudentId] = []
        unobserved: list[StudentId] = []
        records_contract: dict[str, AttendanceRecordContract] = {}

        for sid, rec in self._student_records.items():
            contract = rec.to_contract()
            records_contract[str(sid)] = contract

            if contract.status == AttendanceStatus.PRESENT:
                present.append(sid)
            elif rec.state == StudentAttendanceState.LEFT:
                left.append(sid)
            elif contract.status == AttendanceStatus.ABSENT:
                absent.append(sid)
            else:
                unobserved.append(sid)

        return AttendanceSessionSummary(
            session_id=self.session_id,
            mode=self.mode.value,
            session_state=self.state,
            started_at=self.started_at,
            ended_at=self.ended_at,
            total_duration_seconds=round(duration, 2),
            present_students=present,
            absent_students=absent,
            left_students=left,
            unobserved_students=unobserved,
            records=records_contract,
            total_events=len(self._events),
            policy_version=self.policy.policy_version,
        )

    def get_events(self) -> list[AttendanceEvent]:
        """Return chronological copy of all session audit events."""
        with self._lock:
            return list(self._events)

    def get_records(self) -> dict[StudentId, AttendanceRecordContract]:
        """Return copy of all student canonical attendance records."""
        with self._lock:
            return {sid: rec.to_contract() for sid, rec in self._student_records.items()}

    def get_student_record(self, student_id: StudentId) -> Optional[AttendanceRecordContract]:
        """Retrieve canonical record for a student."""
        with self._lock:
            rec = self._student_records.get(student_id)
            return rec.to_contract() if rec else None
