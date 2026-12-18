"""Unit tests for Phase 9 Attendance State Machine.

Tests deterministic state transition rules for students and session lifecycle.
"""

from datetime import datetime, timedelta, timezone
import pytest

from app.attendance.policy import AttendancePolicy
from app.attendance.record import StudentSessionRecord
from app.attendance.state_machine import (
    SessionLifecycleStateMachine,
    StudentAttendanceStateMachine,
)
from app.config.schema import AttendanceConfig
from app.core.contracts import Evidence
from app.core.types import (
    AttendanceEventType,
    AttendanceReasonCode,
    AttendanceSessionState,
    AttendanceStatus,
    EvidenceOverallState,
    StudentAttendanceState,
    StudentId,
    TrackId,
)


def _make_evidence(
    student_id: str = "STU001",
    overall_state: EvidenceOverallState = EvidenceOverallState.IDENTITY_VERIFIED,
    attendance_eligible: bool = True,
    overall_score: float = 0.92,
    timestamp: datetime | None = None,
) -> Evidence:
    return Evidence(
        track_id=TrackId(101),
        student_id=StudentId(student_id),
        student_name="Alice",
        overall_state=overall_state,
        overall_score=overall_score,
        attendance_eligible=attendance_eligible,
        identity_score=overall_score,
        identity_margin=0.25,
        identity_consistency=1.0,
        passive_pad_score=0.95,
        temporal_pad_score=0.90,
        timestamp=timestamp or datetime.now(timezone.utc),
    )


class TestStudentAttendanceStateMachine:
    """Test student state transition rules."""

    def test_valid_transitions_allowed(self) -> None:
        assert StudentAttendanceStateMachine.can_transition(
            StudentAttendanceState.SESSION_NOT_STARTED, StudentAttendanceState.OBSERVED
        )
        assert StudentAttendanceStateMachine.can_transition(
            StudentAttendanceState.OBSERVED, StudentAttendanceState.CANDIDATE
        )
        assert StudentAttendanceStateMachine.can_transition(
            StudentAttendanceState.CANDIDATE, StudentAttendanceState.VERIFYING
        )
        assert StudentAttendanceStateMachine.can_transition(
            StudentAttendanceState.VERIFYING, StudentAttendanceState.PRESENT
        )
        assert StudentAttendanceStateMachine.can_transition(
            StudentAttendanceState.PRESENT, StudentAttendanceState.TEMPORARILY_UNOBSERVED
        )
        assert StudentAttendanceStateMachine.can_transition(
            StudentAttendanceState.TEMPORARILY_UNOBSERVED, StudentAttendanceState.LEFT
        )
        assert StudentAttendanceStateMachine.can_transition(
            StudentAttendanceState.LEFT, StudentAttendanceState.PRESENT
        )

    def test_invalid_transitions_rejected(self) -> None:
        # Cannot jump from SESSION_NOT_STARTED directly to PRESENT without evidence
        assert not StudentAttendanceStateMachine.can_transition(
            StudentAttendanceState.SESSION_NOT_STARTED, StudentAttendanceState.PRESENT
        )
        # Cannot transition out of FINALIZED
        assert not StudentAttendanceStateMachine.can_transition(
            StudentAttendanceState.FINALIZED, StudentAttendanceState.PRESENT
        )
        assert not StudentAttendanceStateMachine.can_transition(
            StudentAttendanceState.FINALIZED, StudentAttendanceState.OBSERVED
        )
        # Cannot transition from LEFT to CANDIDATE
        assert not StudentAttendanceStateMachine.can_transition(
            StudentAttendanceState.LEFT, StudentAttendanceState.CANDIDATE
        )

    def test_evidence_evaluation_progression(self) -> None:
        cfg = AttendanceConfig()
        cfg.verification.min_valid_observations = 4
        cfg.verification.min_evidence_duration_seconds = 3.0
        policy = AttendancePolicy.from_config(cfg)
        record = StudentSessionRecord.create(StudentId("STU001"), "Alice")

        now = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)

        # 1st observation -> CANDIDATE
        ev1 = _make_evidence(timestamp=now)
        evt1 = StudentAttendanceStateMachine.evaluate_evidence(record, ev1, policy, now)
        assert evt1 is not None
        assert evt1.new_state == StudentAttendanceState.CANDIDATE
        assert record.state == StudentAttendanceState.CANDIDATE

        # 2nd observation -> VERIFYING
        now2 = now + timedelta(seconds=1)
        ev2 = _make_evidence(timestamp=now2)
        evt2 = StudentAttendanceStateMachine.evaluate_evidence(record, ev2, policy, now2)
        assert evt2 is not None
        assert evt2.new_state == StudentAttendanceState.VERIFYING
        assert record.state == StudentAttendanceState.VERIFYING

        # 3rd observation -> still VERIFYING (need 5 observations and 3.0s duration)
        now3 = now + timedelta(seconds=2)
        ev3 = _make_evidence(timestamp=now3)
        evt3 = StudentAttendanceStateMachine.evaluate_evidence(record, ev3, policy, now3)
        assert evt3 is None  # no state change yet
        assert record.state == StudentAttendanceState.VERIFYING

        # 4th observation (t=3s, count=4) -> PRESENT!
        now4 = now + timedelta(seconds=3)
        ev4 = _make_evidence(timestamp=now4)
        evt4 = StudentAttendanceStateMachine.evaluate_evidence(record, ev4, policy, now4)
        assert evt4 is not None
        assert evt4.new_state == StudentAttendanceState.PRESENT
        assert evt4.status == AttendanceStatus.PRESENT
        assert record.state == StudentAttendanceState.PRESENT
        assert record.is_present is True
        assert record.arrival_time == now4

    def test_timeouts_grace_and_departure(self) -> None:
        cfg = AttendanceConfig()
        cfg.continuous.temporary_unobserved_grace_seconds = 10.0
        cfg.continuous.departure_timeout_seconds = 30.0
        policy = AttendancePolicy.from_config(cfg)
        record = StudentSessionRecord.create(StudentId("STU001"), "Alice")

        t0 = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)
        record.state = StudentAttendanceState.PRESENT
        record.status = AttendanceStatus.PRESENT
        record.last_observed_at = t0

        # After 5s: within grace period, no change
        evt = StudentAttendanceStateMachine.evaluate_timeouts(record, policy, t0 + timedelta(seconds=5))
        assert evt is None
        assert record.state == StudentAttendanceState.PRESENT

        # After 12s: grace period expired -> TEMPORARILY_UNOBSERVED
        evt = StudentAttendanceStateMachine.evaluate_timeouts(record, policy, t0 + timedelta(seconds=12))
        assert evt is not None
        assert evt.new_state == StudentAttendanceState.TEMPORARILY_UNOBSERVED
        assert evt.status == AttendanceStatus.PRESENT  # still PRESENT status during grace
        assert record.state == StudentAttendanceState.TEMPORARILY_UNOBSERVED

        # After 25s: still within departure timeout
        evt = StudentAttendanceStateMachine.evaluate_timeouts(record, policy, t0 + timedelta(seconds=25))
        assert evt is None
        assert record.state == StudentAttendanceState.TEMPORARILY_UNOBSERVED

        # After 32s: departure timeout exceeded -> LEFT
        evt = StudentAttendanceStateMachine.evaluate_timeouts(record, policy, t0 + timedelta(seconds=32))
        assert evt is not None
        assert evt.new_state == StudentAttendanceState.LEFT
        assert evt.status == AttendanceStatus.ABSENT
        assert record.state == StudentAttendanceState.LEFT
        assert record.departure_time == t0 + timedelta(seconds=32)

    def test_student_returns_from_temporary_absence(self) -> None:
        cfg = AttendanceConfig()
        policy = AttendancePolicy.from_config(cfg)
        record = StudentSessionRecord.create(StudentId("STU001"), "Alice")
        record.state = StudentAttendanceState.TEMPORARILY_UNOBSERVED
        record.status = AttendanceStatus.PRESENT

        now = datetime(2026, 9, 11, 10, 5, 0, tzinfo=timezone.utc)
        ev = _make_evidence(timestamp=now)

        evt = StudentAttendanceStateMachine.evaluate_evidence(record, ev, policy, now)
        assert evt is not None
        assert evt.new_state == StudentAttendanceState.PRESENT
        assert evt.event_type == AttendanceEventType.STUDENT_RETURNED
        assert record.state == StudentAttendanceState.PRESENT


class TestSessionLifecycleStateMachine:
    """Test session lifecycle transitions."""

    def test_session_lifecycle_flow(self) -> None:
        assert SessionLifecycleStateMachine.can_transition(
            AttendanceSessionState.IDLE, AttendanceSessionState.ACTIVE
        )
        assert SessionLifecycleStateMachine.can_transition(
            AttendanceSessionState.ACTIVE, AttendanceSessionState.PAUSED
        )
        assert SessionLifecycleStateMachine.can_transition(
            AttendanceSessionState.PAUSED, AttendanceSessionState.ACTIVE
        )
        assert SessionLifecycleStateMachine.can_transition(
            AttendanceSessionState.ACTIVE, AttendanceSessionState.FINALIZED
        )
        assert SessionLifecycleStateMachine.can_transition(
            AttendanceSessionState.FINALIZED, AttendanceSessionState.IDLE
        )

    def test_invalid_session_transitions(self) -> None:
        # Cannot pause an IDLE session
        assert not SessionLifecycleStateMachine.can_transition(
            AttendanceSessionState.IDLE, AttendanceSessionState.PAUSED
        )
        # Cannot finalize an IDLE session directly
        assert not SessionLifecycleStateMachine.can_transition(
            AttendanceSessionState.IDLE, AttendanceSessionState.FINALIZED
        )
