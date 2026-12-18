"""Integration tests for Pipeline with Phase 9 ProductionAttendanceEngine active.

Verifies end-to-end multi-cycle pipeline runs with TwoStageEvidenceFusionEngine
and ProductionAttendanceEngine:
  - Pipeline initializes and starts attendance session.
  - Evidence outputs feed Step 6 attendance decision.
  - Pipeline Step 6.1 invokes attendance lifecycle tick.
  - Accumulated cycles transition students to PRESENT.
  - Finalized session generates valid AttendanceSessionSummary.
"""

from datetime import datetime, timezone
from typing import Any
import pytest

from app.attendance.engine import ProductionAttendanceEngine
from app.config.manager import ConfigManager
from app.core.contracts import AttendanceSessionSummary, RecognitionResult
from app.core.types import AttendanceEventType, AttendanceStatus, DetectionSecurityState, StudentAttendanceState
from app.evidence.engine import TwoStageEvidenceFusionEngine
from app.monitoring.metrics import MetricsCollector
from app.pipeline.pipeline import Pipeline
from mocks.providers import (
    MockCameraProvider,
    MockFaceDetector,
    MockFaceQualityAnalyzer,
    MockLivenessProvider,
    MockPersonDetector,
    MockRecognitionProvider,
    MockTracker,
    MockVisualizationProvider,
)


class MockRecognizedStudentProvider(MockRecognitionProvider):
    """Mock recognition provider returning verified student."""

    def recognize(
        self,
        face: Any,
        frame: Any,
        quality: Any,
        liveness: Any = None,
        temporal_obs: Any = None,
        **kwargs: Any,
    ) -> RecognitionResult:
        from app.core.types import RecognitionState, StudentId
        return RecognitionResult(
            student_id=StudentId("STU001"),
            student_name="Alice",
            similarity=0.92,
            margin=0.25,
            confidence=0.92,
            candidates=[],
            is_recognized=True,
            state=RecognitionState.IDENTIFIED,
            attendance_eligible=True,
            track_id=face.track_id,
            timestamp=datetime.now(timezone.utc),
        )


class PersistentMockTracker(MockTracker):
    """Mock tracker that maintains consistent track IDs across frames."""

    def update(self, detections: Any, frame: Any) -> list[Any]:
        from app.core.contracts import PersonTrack
        from app.core.types import ObservationType, PersonState, TrackId, TrackState
        tracks = []
        for i, det in enumerate(detections):
            tracks.append(
                PersonTrack(
                    track_id=TrackId(i + 1),
                    source_id=frame.source_id,
                    bbox=det.bbox,
                    confidence=det.confidence,
                    track_state=TrackState.CONFIRMED,
                    observation_type=ObservationType.DETECTED,
                    age=1,
                    hits=1,
                    consecutive_hits=1,
                    consecutive_misses=0,
                    time_since_update=0,
                    state=PersonState.TRACKING,
                    first_seen_timestamp=frame.timestamp,
                    last_seen_timestamp=frame.timestamp,
                )
            )
        self._tracks = tracks
        return tracks


def _build_pipeline_with_attendance_engine() -> Pipeline:
    config = ConfigManager.load()
    config.evidence.require_temporal_liveness = False
    config.evidence.min_observation_interval_seconds = 0.0
    config.evidence.min_observations = 1
    config.evidence.min_identity_observations = 1
    config.evidence.min_liveness_observations = 1

    config.attendance.mode = "continuous"
    config.attendance.verification.min_valid_observations = 2
    config.attendance.verification.min_evidence_duration_seconds = 0.0

    evidence_engine = TwoStageEvidenceFusionEngine(config=config.evidence)
    attendance_engine = ProductionAttendanceEngine(config=config.attendance)

    return Pipeline(
        config=config,
        camera=MockCameraProvider(),
        detector=MockPersonDetector(num_detections=1),
        tracker=PersistentMockTracker(),
        face_detector=MockFaceDetector(),
        face_quality=MockFaceQualityAnalyzer(),
        liveness=MockLivenessProvider(),
        recognition=MockRecognizedStudentProvider(),
        evidence_engine=evidence_engine,
        attendance_engine=attendance_engine,
        visualization=MockVisualizationProvider(),
        metrics=MetricsCollector(),
    )


class TestAttendancePipelineIntegration:
    """Test suite for Pipeline with ProductionAttendanceEngine."""

    def test_pipeline_cycle_feeds_attendance_engine(self) -> None:
        """Pipeline executes cycles and populates attendance events."""
        pipeline = _build_pipeline_with_attendance_engine()
        pipeline.initialize()

        try:
            # Run 5 cycles
            results = []
            for _ in range(5):
                res = pipeline.run_cycle()
                assert res is not None
                results.append(res)

            # At least some cycles generated attendance events
            all_events = [evt for r in results for evt in r.attendance_events]
            assert len(all_events) > 0

            # Inspect attendance engine records
            records = pipeline._attendance_engine.get_all_records()
            assert len(records) > 0

            # Verify that students have progressed to PRESENT
            present_records = [r for r in records.values() if r.status == AttendanceStatus.PRESENT]
            assert len(present_records) > 0

            # Finalize session and verify summary
            summary = pipeline._attendance_engine.finalize_session()
            assert isinstance(summary, AttendanceSessionSummary)
            assert len(summary.present_students) > 0
        finally:
            pipeline.shutdown()

    def test_pipeline_stationary_student_remains_present_without_spoof_flapping(self) -> None:
        """Stationary student sitting normally remains PRESENT across cycles without flapping to NOT LIVE."""
        pipeline = _build_pipeline_with_attendance_engine()
        pipeline.initialize()

        try:
            # Run 15 continuous pipeline cycles representing ~2 seconds of student sitting still
            for cycle_idx in range(15):
                res = pipeline.run_cycle()
                assert res is not None

                # Verify that no detection is flagged as NOT_LIVE
                for sec_status in res.security_statuses:
                    assert sec_status.security_state != DetectionSecurityState.NOT_LIVE, (
                        f"Cycle {cycle_idx}: Detection security state falsely marked NOT_LIVE!"
                    )

                # Verify that no SPOOF_BLOCKED attendance events occur
                for evt in res.attendance_events:
                    if hasattr(evt, "event_type") and evt.event_type is not None:
                        assert evt.event_type != AttendanceEventType.SPOOF_BLOCKED, (
                            f"Cycle {cycle_idx}: Attendance falsely emitted SPOOF_BLOCKED event!"
                        )

            # Check that the student is PRESENT
            records = pipeline._attendance_engine.get_all_records()
            assert len(records) > 0
            student_rec = next(iter(records.values()))
            assert student_rec.state != StudentAttendanceState.SPOOF_BLOCKED
            assert student_rec.state == StudentAttendanceState.PRESENT
            assert student_rec.status == AttendanceStatus.PRESENT
        finally:
            pipeline.shutdown()
