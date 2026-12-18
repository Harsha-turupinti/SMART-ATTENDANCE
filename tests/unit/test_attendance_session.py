"""Unit tests for AttendanceSession container.

Tests session lifecycle, one-click auto-finalization, continuous mode ticks,
duplicate prevention, and track ID re-identification handling.
"""

from datetime import datetime, timedelta, timezone
import pytest

from app.attendance.policy import AttendancePolicy
from app.attendance.session import AttendanceSession
from app.config.schema import AttendanceConfig
from app.core.contracts import Evidence
from app.core.types import (
    AttendanceEventType,
    AttendanceMode,
    AttendanceSessionState,
    AttendanceStatus,
    EvidenceOverallState,
    StudentAttendanceState,
    StudentId,
    TrackId,
)


def _make_evidence(
    track_id: int = 101,
    student_id: str = "STU001",
    overall_state: EvidenceOverallState = EvidenceOverallState.IDENTITY_VERIFIED,
    attendance_eligible: bool = True,
    overall_score: float = 0.92,
    timestamp: datetime | None = None,
) -> Evidence:
    return Evidence(
        track_id=TrackId(track_id),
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


class TestAttendanceSessionLifecycle:
    """Test session lifecycle controls."""

    def test_start_pause_resume_finalize(self) -> None:
        policy = AttendancePolicy()
        session = AttendanceSession(session_id="sess_01", policy=policy)
        assert session.state == AttendanceSessionState.IDLE

        t0 = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)
        session.start(now=t0)
        assert session.state == AttendanceSessionState.ACTIVE

        session.pause(now=t0 + timedelta(seconds=10))
        assert session.state == AttendanceSessionState.PAUSED

        session.resume(now=t0 + timedelta(seconds=20))
        assert session.state == AttendanceSessionState.ACTIVE

        summary = session.finalize(now=t0 + timedelta(seconds=60))
        assert session.state == AttendanceSessionState.FINALIZED
        assert summary.session_id == "sess_01"
        assert summary.total_duration_seconds == 60.0

    def test_cannot_process_evidence_when_idle_or_paused(self) -> None:
        policy = AttendancePolicy()
        session = AttendanceSession(session_id="sess_01", policy=policy)

        ev = _make_evidence()
        # Idle
        assert session.process_evidence(ev) is None
        assert len(session.get_records()) == 0

        # Paused
        session.start()
        session.pause()
        assert session.process_evidence(ev) is None
        assert len(session.get_records()) == 0


class TestAttendanceSessionOneClickMode:
    """Test one-click window expiration and auto-finalization."""

    def test_one_click_auto_finalize(self) -> None:
        cfg = AttendanceConfig()
        cfg.mode = "quick"
        cfg.quick.observation_window_seconds = 10.0
        cfg.quick.auto_finalize = True
        policy = AttendancePolicy(cfg)

        t0 = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)
        session = AttendanceSession(session_id="sess_quick", policy=policy, mode=AttendanceMode.QUICK, now=t0)
        session.start(now=t0)

        # Process an evidence to mark student PRESENT
        for i in range(4):
            t = t0 + timedelta(seconds=i)
            session.process_evidence(_make_evidence(timestamp=t), now=t)

        record = session.get_student_record(StudentId("STU001"))
        assert record is not None
        assert record.state == StudentAttendanceState.PRESENT

        # Tick at 5s: window not expired
        events = session.tick(now=t0 + timedelta(seconds=5))
        assert session.state == AttendanceSessionState.ACTIVE

        # Tick at 11s: window expired -> auto finalized!
        events = session.tick(now=t0 + timedelta(seconds=11))
        assert session.state == AttendanceSessionState.FINALIZED
        summary = session.finalize(now=t0 + timedelta(seconds=11))
        assert StudentId("STU001") in summary.present_students


class TestAttendanceSessionDuplicatePrevention:
    """Test student-centric invariant: ONE STUDENT = ONE CANONICAL RECORD."""

    def test_track_id_change_updates_same_student_record(self) -> None:
        policy = AttendancePolicy()
        t0 = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)
        session = AttendanceSession(session_id="sess_dup", policy=policy, now=t0)
        session.start(now=t0)

        # Student Alice seen on Track 101
        ev1 = _make_evidence(track_id=101, student_id="STU001", timestamp=t0)
        session.process_evidence(ev1, now=t0)

        records = session.get_records()
        assert len(records) == 1
        rec = records[StudentId("STU001")]
        assert rec.associated_track_ids == [TrackId(101)]

        # Track 101 is lost due to occlusion. Student Alice reappears on Track 205
        t1 = t0 + timedelta(seconds=5)
        ev2 = _make_evidence(track_id=205, student_id="STU001", timestamp=t1)
        session.process_evidence(ev2, now=t1)

        # Invariant check: still exactly ONE record for STU001, tracking both track IDs
        records = session.get_records()
        assert len(records) == 1
        rec = records[StudentId("STU001")]
        assert rec.associated_track_ids == [TrackId(101), TrackId(205)]

        # Track 205 lost, reappears on Track 310
        t2 = t0 + timedelta(seconds=10)
        ev3 = _make_evidence(track_id=310, student_id="STU001", timestamp=t2)
        session.process_evidence(ev3, now=t2)

        records = session.get_records()
        assert len(records) == 1
        rec = records[StudentId("STU001")]
        assert rec.associated_track_ids == [TrackId(101), TrackId(205), TrackId(310)]
