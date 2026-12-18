"""Unit tests for ProductionAttendanceEngine.

Tests engine lifecycle, session management, evidence processing, thread safety,
and latency guarantees.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import time
import pytest

from app.attendance.engine import ProductionAttendanceEngine
from app.config.schema import AttendanceConfig
from app.core.contracts import Evidence
from app.core.types import (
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


class TestProductionAttendanceEngineLifecycle:
    """Test engine initialization, reset, and lifecycle."""

    def test_lifecycle(self) -> None:
        engine = ProductionAttendanceEngine()
        assert not engine._is_initialized

        engine.initialize()
        assert engine._is_initialized
        assert engine.active_session_id is not None

        sid = engine.start_session(session_id="custom_sess_01")
        assert sid == "custom_sess_01"
        assert engine.active_session_id == "custom_sess_01"

        engine.pause_session()
        assert engine._active_session.state == AttendanceSessionState.PAUSED

        engine.resume_session()
        assert engine._active_session.state == AttendanceSessionState.ACTIVE

        summary = engine.finalize_session()
        assert summary.session_id == "custom_sess_01"
        assert summary.session_state == AttendanceSessionState.FINALIZED

        engine.shutdown()
        assert not engine._is_initialized

    def test_evidence_processing_and_tick(self) -> None:
        cfg = AttendanceConfig()
        cfg.mode = "continuous"
        cfg.verification.min_valid_observations = 3
        cfg.verification.min_evidence_duration_seconds = 1.0
        engine = ProductionAttendanceEngine(cfg)
        engine.initialize()

        t0 = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)

        # 1. First observation -> CANDIDATE
        evt1 = engine.process_evidence(_make_evidence(timestamp=t0))
        assert evt1 is not None
        assert evt1.new_state == StudentAttendanceState.CANDIDATE

        # 2. Second observation -> VERIFYING
        t1 = t0 + timedelta(seconds=1)
        evt2 = engine.process_evidence(_make_evidence(timestamp=t1))
        assert evt2 is not None
        assert evt2.new_state == StudentAttendanceState.VERIFYING

        # 3. Third observation -> PRESENT
        t2 = t0 + timedelta(seconds=2)
        evt3 = engine.process_evidence(_make_evidence(timestamp=t2))
        assert evt3 is not None
        assert evt3.new_state == StudentAttendanceState.PRESENT

        # Verify records
        rec = engine.get_student_record(StudentId("STU001"))
        assert rec is not None
        assert rec.status == AttendanceStatus.PRESENT
        assert rec.state == StudentAttendanceState.PRESENT

        # Tick at current time -> no timeout
        events = engine.tick(t2)
        assert len(events) == 0


class TestProductionAttendanceEngineThreadSafetyAndPerformance:
    """Test thread safety under concurrent requests and latency performance."""

    def test_concurrent_evidence_processing(self) -> None:
        engine = ProductionAttendanceEngine()
        engine.initialize()

        num_students = 20
        observations_per_student = 10

        t0 = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)

        def worker(student_idx: int) -> None:
            sid = f"STU_{student_idx:03d}"
            for step in range(observations_per_student):
                t = t0 + timedelta(seconds=step)
                ev = _make_evidence(
                    track_id=100 + student_idx,
                    student_id=sid,
                    timestamp=t,
                )
                engine.process_evidence(ev)

        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(worker, range(num_students)))

        records = engine.get_all_records()
        assert len(records) == num_students

        for idx in range(num_students):
            sid = StudentId(f"STU_{idx:03d}")
            assert sid in records
            rec = records[sid]
            assert rec.state == StudentAttendanceState.PRESENT
            assert rec.status == AttendanceStatus.PRESENT

    def test_sub_millisecond_processing_latency(self) -> None:
        engine = ProductionAttendanceEngine()
        engine.initialize()

        t0 = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)
        ev = _make_evidence(timestamp=t0)

        # Warmup
        for _ in range(10):
            engine.process_evidence(ev)

        # Measure 1000 calls
        latencies: list[float] = []
        for i in range(1000):
            t = t0 + timedelta(milliseconds=i * 33)
            ev = _make_evidence(timestamp=t)
            start = time.perf_counter()
            engine.process_evidence(ev)
            latencies.append((time.perf_counter() - start) * 1000.0)

        avg_latency = sum(latencies) / len(latencies)
        p99_latency = sorted(latencies)[int(len(latencies) * 0.99)]

        # Must be well below 0.5 ms (typically 0.01 - 0.05 ms)
        assert avg_latency < 0.5, f"Avg latency too high: {avg_latency:.4f} ms"
        assert p99_latency < 1.0, f"P99 latency too high: {p99_latency:.4f} ms"
