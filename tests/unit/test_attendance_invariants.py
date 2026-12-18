"""Unit tests for Phase 9 Attendance Engine Security Invariants.

Enforces strict fail-closed properties:
  - RECOGNIZED != ATTENDANCE
  - SPOOF_BLOCKED presentation attack veto
  - AMBIGUOUS look-alike candidate veto
  - UNKNOWN visitor/unregistered veto
  - Stale evidence age expiration
"""

from datetime import datetime, timedelta, timezone
import pytest

from app.attendance.policy import AttendancePolicy
from app.attendance.record import StudentSessionRecord
from app.attendance.session import AttendanceSession
from app.attendance.state_machine import StudentAttendanceStateMachine
from app.config.schema import AttendanceConfig
from app.core.contracts import Evidence
from app.core.types import (
    AttendanceEventType,
    AttendanceReasonCode,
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
    passive_pad_score: float = 0.95,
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
        passive_pad_score=passive_pad_score,
        temporal_pad_score=0.90,
        timestamp=timestamp or datetime.now(timezone.utc),
    )


class TestAttendanceSecurityInvariants:
    """Security invariant tests."""

    def test_invariant_recognized_does_not_equal_attendance(self) -> None:
        """High recognition similarity without attendance_eligible cannot mark PRESENT."""
        policy = AttendancePolicy()
        record = StudentSessionRecord.create(StudentId("STU001"), "Alice")
        now = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)

        # High similarity but attendance_eligible=False (e.g. pending liveness or low quality)
        ev = _make_evidence(
            student_id="STU001",
            overall_state=EvidenceOverallState.INSUFFICIENT_EVIDENCE,
            attendance_eligible=False,
            overall_score=0.95,
            timestamp=now,
        )

        for i in range(10):
            t = now + timedelta(seconds=i)
            StudentAttendanceStateMachine.evaluate_evidence(record, ev, policy, t)
            # Invariant: Must NEVER become PRESENT
            assert record.state != StudentAttendanceState.PRESENT
            assert record.status != AttendanceStatus.PRESENT

        assert record.state == StudentAttendanceState.INSUFFICIENT_EVIDENCE

    def test_invariant_spoof_attack_triggers_immediate_veto(self) -> None:
        """Spoof presentation attack vetoes state and blocks student."""
        policy = AttendancePolicy()
        record = StudentSessionRecord.create(StudentId("STU001"), "Alice")
        record.state = StudentAttendanceState.VERIFYING
        now = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)

        spoof_ev = _make_evidence(
            student_id="STU001",
            overall_state=EvidenceOverallState.SPOOF_BLOCKED,
            attendance_eligible=False,
            overall_score=0.0,
            passive_pad_score=0.05,
            timestamp=now,
        )

        evt = StudentAttendanceStateMachine.evaluate_evidence(record, spoof_ev, policy, now)
        assert evt is not None
        assert evt.new_state == StudentAttendanceState.SPOOF_BLOCKED
        assert evt.status == AttendanceStatus.REVIEW_REQUIRED
        assert AttendanceReasonCode.SPOOF_ATTACK_DETECTED in evt.reason_codes
        assert record.state == StudentAttendanceState.SPOOF_BLOCKED

    def test_invariant_ambiguous_identity_triggers_veto(self) -> None:
        """Ambiguous identity match (close 2nd candidate) vetoes and requires review."""
        policy = AttendancePolicy()
        record = StudentSessionRecord.create(StudentId("STU001"), "Alice")
        record.state = StudentAttendanceState.CANDIDATE
        now = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)

        ambig_ev = _make_evidence(
            student_id="STU001",
            overall_state=EvidenceOverallState.AMBIGUOUS,
            attendance_eligible=False,
            overall_score=0.72,
            timestamp=now,
        )

        evt = StudentAttendanceStateMachine.evaluate_evidence(record, ambig_ev, policy, now)
        assert evt is not None
        assert evt.new_state == StudentAttendanceState.AMBIGUOUS
        assert evt.status == AttendanceStatus.REVIEW_REQUIRED
        assert AttendanceReasonCode.IDENTITY_AMBIGUOUS in evt.reason_codes
        assert record.state == StudentAttendanceState.AMBIGUOUS

    def test_invariant_unknown_person_cannot_be_present(self) -> None:
        """Unknown person evidence cannot be marked PRESENT."""
        policy = AttendancePolicy()
        record = StudentSessionRecord.create(StudentId("UNKNOWN_01"), "Unknown")
        now = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)

        unknown_ev = _make_evidence(
            student_id="UNKNOWN_01",
            overall_state=EvidenceOverallState.UNKNOWN,
            attendance_eligible=False,
            overall_score=0.1,
            timestamp=now,
        )

        evt = StudentAttendanceStateMachine.evaluate_evidence(record, unknown_ev, policy, now)
        assert evt is not None
        assert evt.new_state == StudentAttendanceState.UNKNOWN
        assert evt.status == AttendanceStatus.UNKNOWN
        assert record.state == StudentAttendanceState.UNKNOWN

    def test_invariant_stale_evidence_is_ignored(self) -> None:
        """Stale evidence older than max_evidence_age_seconds is dropped."""
        cfg = AttendanceConfig()
        cfg.verification.max_evidence_age_seconds = 5.0
        policy = AttendancePolicy(cfg)

        record = StudentSessionRecord.create(StudentId("STU001"), "Alice")
        record.state = StudentAttendanceState.CANDIDATE

        now = datetime(2026, 9, 11, 10, 0, 10, tzinfo=timezone.utc)
        # Evidence from 10 seconds ago (> 5.0s max age)
        stale_ev = _make_evidence(
            student_id="STU001",
            overall_state=EvidenceOverallState.IDENTITY_VERIFIED,
            attendance_eligible=True,
            overall_score=0.95,
            timestamp=now - timedelta(seconds=8),
        )

        evt = StudentAttendanceStateMachine.evaluate_evidence(record, stale_ev, policy, now)
        # Stale evidence must be discarded without state change
        assert evt is None
        assert record.state == StudentAttendanceState.CANDIDATE
        assert record.valid_observation_count == 0
