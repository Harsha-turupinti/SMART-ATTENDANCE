"""Integration Scenario Tests for Phase 9 Attendance Engine.

Tests 10 real-world classroom operational scenarios:
  1. Normal Registered Student
  2. Unregistered / Unknown Person
  3. Spoof Presentation Attack
  4. Temporary Occlusion & Reappearance
  5. Late Arrival
  6. Confirmed Early Departure
  7. Re-identification across Track Reassignment
  8. Transient Signal Fluctuation (Hysteresis)
  9. Ambiguous Look-alike Candidates
  10. Multi-Student Simultaneous Scaling
"""

from datetime import datetime, timedelta, timezone
import pytest

from app.attendance.engine import ProductionAttendanceEngine
from app.config.schema import AttendanceConfig
from app.core.contracts import Evidence
from app.core.types import (
    AttendanceEventType,
    AttendanceMode,
    AttendanceReasonCode,
    AttendanceStatus,
    EvidenceOverallState,
    StudentAttendanceState,
    StudentId,
    TrackId,
)


def _make_evidence(
    track_id: int,
    student_id: str | None,
    overall_state: EvidenceOverallState,
    attendance_eligible: bool,
    overall_score: float = 0.90,
    passive_pad_score: float = 0.95,
    timestamp: datetime | None = None,
    student_name: str | None = None,
) -> Evidence:
    return Evidence(
        track_id=TrackId(track_id),
        student_id=StudentId(student_id) if student_id else None,
        student_name=student_name or ("Alice" if student_id else None),
        overall_state=overall_state,
        overall_score=overall_score,
        attendance_eligible=attendance_eligible,
        identity_score=overall_score if student_id else 0.0,
        identity_margin=0.25 if student_id else 0.0,
        identity_consistency=1.0 if student_id else 0.0,
        passive_pad_score=passive_pad_score,
        temporal_pad_score=0.90,
        timestamp=timestamp or datetime.now(timezone.utc),
    )


class TestClassroomAttendanceScenarios:
    """10 Real-world classroom attendance scenario validations."""

    def test_scenario_1_normal_registered_student(self) -> None:
        """Scenario 1: Normal registered student arrives and verifies smoothly."""
        cfg = AttendanceConfig(mode="continuous")
        cfg.verification.min_valid_observations = 3
        cfg.verification.min_evidence_duration_seconds = 1.0
        engine = ProductionAttendanceEngine(cfg)
        engine.initialize()

        t0 = datetime(2026, 9, 11, 9, 0, 0, tzinfo=timezone.utc)

        # Observations over 2 seconds
        for step in range(3):
            t = t0 + timedelta(seconds=step)
            ev = _make_evidence(101, "STU_001", EvidenceOverallState.IDENTITY_VERIFIED, True, timestamp=t)
            engine.process_evidence(ev)

        rec = engine.get_student_record(StudentId("STU_001"))
        assert rec is not None
        assert rec.status == AttendanceStatus.PRESENT
        assert rec.state == StudentAttendanceState.PRESENT
        assert rec.valid_observation_count == 3
        assert rec.arrival_time == t0 + timedelta(seconds=2)

    def test_scenario_2_unknown_visitor(self) -> None:
        """Scenario 2: Unregistered visitor enters classroom -> fail-closed, marked UNKNOWN."""
        cfg = AttendanceConfig(mode="continuous")
        engine = ProductionAttendanceEngine(cfg)
        engine.initialize()

        t0 = datetime(2026, 9, 11, 9, 0, 0, tzinfo=timezone.utc)
        ev = _make_evidence(102, "UNKNOWN_PERSON", EvidenceOverallState.UNKNOWN, False, overall_score=0.1, timestamp=t0)
        evt = engine.process_evidence(ev)

        assert evt is not None
        assert evt.new_state == StudentAttendanceState.UNKNOWN
        assert evt.status == AttendanceStatus.UNKNOWN

        rec = engine.get_student_record(StudentId("UNKNOWN_PERSON"))
        assert rec is not None
        assert rec.state == StudentAttendanceState.UNKNOWN
        assert rec.status == AttendanceStatus.UNKNOWN

    def test_scenario_3_spoof_presentation_attack(self) -> None:
        """Scenario 3: Photo or replay attack -> fail-closed, immediate SPOOF_BLOCKED."""
        cfg = AttendanceConfig(mode="continuous")
        engine = ProductionAttendanceEngine(cfg)
        engine.initialize()

        t0 = datetime(2026, 9, 11, 9, 0, 0, tzinfo=timezone.utc)
        spoof_ev = _make_evidence(
            103,
            "STU_003",
            EvidenceOverallState.SPOOF_BLOCKED,
            attendance_eligible=False,
            overall_score=0.0,
            passive_pad_score=0.05,
            timestamp=t0,
        )

        evt = engine.process_evidence(spoof_ev)
        assert evt is not None
        assert evt.new_state == StudentAttendanceState.SPOOF_BLOCKED
        assert evt.status == AttendanceStatus.REVIEW_REQUIRED

        rec = engine.get_student_record(StudentId("STU_003"))
        assert rec is not None
        assert rec.state == StudentAttendanceState.SPOOF_BLOCKED

    def test_scenario_4_temporary_occlusion_and_reappearance(self) -> None:
        """Scenario 4: Student looks away or gets briefly occluded, then reappears."""
        cfg = AttendanceConfig(mode="continuous")
        cfg.continuous.temporary_unobserved_grace_seconds = 10.0
        cfg.continuous.departure_timeout_seconds = 30.0
        cfg.verification.min_valid_observations = 3
        cfg.verification.min_evidence_duration_seconds = 1.0
        engine = ProductionAttendanceEngine(cfg)
        engine.initialize()

        t0 = datetime(2026, 9, 11, 9, 0, 0, tzinfo=timezone.utc)

        # Mark PRESENT
        for step in range(3):
            t = t0 + timedelta(seconds=step)
            engine.process_evidence(_make_evidence(104, "STU_004", EvidenceOverallState.IDENTITY_VERIFIED, True, timestamp=t))

        rec = engine.get_student_record(StudentId("STU_004"))
        assert rec.state == StudentAttendanceState.PRESENT

        # Student drops out of view for 15s (grace is 10s)
        t_tick = t0 + timedelta(seconds=17)
        engine.tick(t_tick)

        rec = engine.get_student_record(StudentId("STU_004"))
        assert rec.state == StudentAttendanceState.TEMPORARILY_UNOBSERVED
        assert rec.status == AttendanceStatus.PRESENT  # Still considered present during grace!

        # Student reappears before departure timeout (30s)
        t_return = t0 + timedelta(seconds=22)
        evt = engine.process_evidence(_make_evidence(104, "STU_004", EvidenceOverallState.IDENTITY_VERIFIED, True, timestamp=t_return))
        assert evt is not None
        assert evt.new_state == StudentAttendanceState.PRESENT
        assert evt.event_type == AttendanceEventType.STUDENT_RETURNED

    def test_scenario_5_late_arrival(self) -> None:
        """Scenario 5: Student arrives 15 minutes after session started."""
        cfg = AttendanceConfig(mode="continuous")
        cfg.verification.min_valid_observations = 3
        cfg.verification.min_evidence_duration_seconds = 1.0
        engine = ProductionAttendanceEngine(cfg)
        engine.initialize()

        t0 = datetime(2026, 9, 11, 9, 0, 0, tzinfo=timezone.utc)
        # Session started at t0. Student arrives at t0 + 15 mins
        t_late = t0 + timedelta(minutes=15)

        for step in range(3):
            t = t_late + timedelta(seconds=step)
            engine.process_evidence(_make_evidence(105, "STU_005", EvidenceOverallState.IDENTITY_VERIFIED, True, timestamp=t))

        rec = engine.get_student_record(StudentId("STU_005"))
        assert rec is not None
        assert rec.state == StudentAttendanceState.PRESENT
        assert rec.arrival_time == t_late + timedelta(seconds=2)

    def test_scenario_6_confirmed_departure(self) -> None:
        """Scenario 6: Student leaves classroom; grace period and departure timeout expire."""
        cfg = AttendanceConfig(mode="continuous")
        cfg.continuous.temporary_unobserved_grace_seconds = 10.0
        cfg.continuous.departure_timeout_seconds = 25.0
        cfg.verification.min_valid_observations = 3
        cfg.verification.min_evidence_duration_seconds = 1.0
        engine = ProductionAttendanceEngine(cfg)
        engine.initialize()

        t0 = datetime(2026, 9, 11, 9, 0, 0, tzinfo=timezone.utc)

        # Mark PRESENT
        for step in range(3):
            t = t0 + timedelta(seconds=step)
            engine.process_evidence(_make_evidence(106, "STU_006", EvidenceOverallState.IDENTITY_VERIFIED, True, timestamp=t))

        # At t0 + 15s -> grace expires -> TEMPORARILY_UNOBSERVED
        engine.tick(t0 + timedelta(seconds=15))
        assert engine.get_student_record(StudentId("STU_006")).state == StudentAttendanceState.TEMPORARILY_UNOBSERVED

        # At t0 + 30s -> departure timeout (25s) exceeded -> LEFT
        engine.tick(t0 + timedelta(seconds=30))
        rec = engine.get_student_record(StudentId("STU_006"))
        assert rec.state == StudentAttendanceState.LEFT
        assert rec.status == AttendanceStatus.ABSENT
        assert rec.departure_time == t0 + timedelta(seconds=30)

    def test_scenario_7_track_reassignment_reidentification(self) -> None:
        """Scenario 7: Vision track changes (Track 107 -> lost -> Track 309). No duplicate records."""
        cfg = AttendanceConfig(mode="continuous")
        engine = ProductionAttendanceEngine(cfg)
        engine.initialize()

        t0 = datetime(2026, 9, 11, 9, 0, 0, tzinfo=timezone.utc)
        # Track 107
        engine.process_evidence(_make_evidence(107, "STU_007", EvidenceOverallState.IDENTITY_VERIFIED, True, timestamp=t0))

        # Track 309 for same student
        t1 = t0 + timedelta(seconds=5)
        engine.process_evidence(_make_evidence(309, "STU_007", EvidenceOverallState.IDENTITY_VERIFIED, True, timestamp=t1))

        records = engine.get_all_records()
        assert len(records) == 1
        rec = records[StudentId("STU_007")]
        assert TrackId(107) in rec.associated_track_ids
        assert TrackId(309) in rec.associated_track_ids

    def test_scenario_8_recognition_fluctuation_hysteresis(self) -> None:
        """Scenario 8: A single bad/noisy frame does not flap PRESENT state to absent."""
        cfg = AttendanceConfig(mode="continuous")
        cfg.verification.min_valid_observations = 3
        cfg.verification.min_evidence_duration_seconds = 1.0
        engine = ProductionAttendanceEngine(cfg)
        engine.initialize()

        t0 = datetime(2026, 9, 11, 9, 0, 0, tzinfo=timezone.utc)

        # Reach PRESENT
        for step in range(3):
            t = t0 + timedelta(seconds=step)
            engine.process_evidence(_make_evidence(108, "STU_008", EvidenceOverallState.IDENTITY_VERIFIED, True, timestamp=t))

        assert engine.get_student_record(StudentId("STU_008")).state == StudentAttendanceState.PRESENT

        # Single frame with low quality / insufficient evidence
        t_noisy = t0 + timedelta(seconds=4)
        noisy_ev = _make_evidence(108, "STU_008", EvidenceOverallState.INSUFFICIENT_EVIDENCE, False, timestamp=t_noisy)
        engine.process_evidence(noisy_ev)

        # Hysteresis: Still PRESENT!
        assert engine.get_student_record(StudentId("STU_008")).state == StudentAttendanceState.PRESENT

    def test_scenario_9_ambiguous_look_alike_candidates(self) -> None:
        """Scenario 9: Close look-alike candidate fails closed with AMBIGUOUS."""
        cfg = AttendanceConfig(mode="continuous")
        engine = ProductionAttendanceEngine(cfg)
        engine.initialize()

        t0 = datetime(2026, 9, 11, 9, 0, 0, tzinfo=timezone.utc)
        ambig_ev = _make_evidence(
            109,
            "STU_009",
            EvidenceOverallState.AMBIGUOUS,
            attendance_eligible=False,
            overall_score=0.70,
            timestamp=t0,
        )

        engine.process_evidence(ambig_ev)
        rec = engine.get_student_record(StudentId("STU_009"))
        assert rec is not None
        assert rec.state == StudentAttendanceState.AMBIGUOUS
        assert rec.status == AttendanceStatus.REVIEW_REQUIRED

    def test_scenario_10_multi_student_scaling(self) -> None:
        """Scenario 10: 10 students simultaneous classroom verification."""
        cfg = AttendanceConfig(mode="continuous")
        cfg.verification.min_valid_observations = 3
        cfg.verification.min_evidence_duration_seconds = 1.0
        engine = ProductionAttendanceEngine(cfg)
        engine.initialize()

        t0 = datetime(2026, 9, 11, 9, 0, 0, tzinfo=timezone.utc)

        num_students = 10
        for step in range(3):
            t = t0 + timedelta(seconds=step)
            for sid_num in range(1, num_students + 1):
                ev = _make_evidence(
                    track_id=100 + sid_num,
                    student_id=f"STU_{sid_num:03d}",
                    overall_state=EvidenceOverallState.IDENTITY_VERIFIED,
                    attendance_eligible=True,
                    timestamp=t,
                )
                engine.process_evidence(ev)

        summary = engine.finalize_session()
        assert len(summary.present_students) == 10
        for sid_num in range(1, num_students + 1):
            assert StudentId(f"STU_{sid_num:03d}") in summary.present_students
