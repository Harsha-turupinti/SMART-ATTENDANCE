"""Integration tests for Phase 6 temporal liveness in the end-to-end Pipeline."""

from datetime import datetime, timedelta, timezone
import numpy as np
import pytest

from app.config.schema import AppConfig, TemporalLivenessConfig
from app.core.contracts import (
    BoundingBox,
    FaceDetection,
    FaceQuality,
    Frame,
    PersonDetection,
    Track,
)
from app.core.types import (
    DetectionSecurityState,
    FaceQualityLevel,
    LivenessState,
    PadDecision,
    PersonState,
    TemporalLivenessState,
    TrackId,
)
from app.monitoring.metrics import MetricsCollector
from app.pipeline.pipeline import Pipeline
from app.temporal.provider import TemporalLivenessProvider
from mocks.providers import (
    MockAttendanceEngine,
    MockCameraProvider,
    MockEvidenceEngine,
    MockFaceDetector,
    MockFaceQualityAnalyzer,
    MockLivenessProvider,
    MockPersonDetector,
    MockRecognitionProvider,
    MockTracker,
    MockVisualizationProvider,
)


class ControllableFaceDetector(MockFaceDetector):
    """Face detector that produces faces with explicit track IDs and movement."""

    def __init__(self) -> None:
        super().__init__()
        self.face_x = 100.0
        self.face_y = 100.0

    def detect(self, frame, regions=None):
        bbox = BoundingBox(
            x1=self.face_x - 30,
            y1=self.face_y - 30,
            x2=self.face_x + 30,
            y2=self.face_y + 30,
        )
        return [
            FaceDetection(
                bbox=bbox,
                confidence=0.95,
                track_id=TrackId(1),
            )
        ]


class ControllableTracker(MockTracker):
    """Tracker that returns a controlled list of active tracks."""

    def __init__(self) -> None:
        super().__init__()
        self.tracks = [
            Track(
                track_id=TrackId(1),
                bbox=BoundingBox(x1=50, y1=50, x2=200, y2=400),
                confidence=0.95,
                state=PersonState.TRACKING,
            )
        ]

    def update(self, detections, frame):
        return list(self.tracks)


class TestTemporalPipelineIntegration:
    def test_pipeline_with_temporal_provider(self) -> None:
        config = AppConfig()
        temporal_config = TemporalLivenessConfig(
            min_observations=5,
            consecutive_live_required=2,
            sampling_interval_ms=10.0,
        )
        temporal_provider = TemporalLivenessProvider(config=temporal_config)
        metrics = MetricsCollector()

        face_detector = ControllableFaceDetector()
        tracker = ControllableTracker()

        pipeline = Pipeline(
            config=config,
            camera=MockCameraProvider(),
            detector=MockPersonDetector(),
            tracker=tracker,
            face_detector=face_detector,
            face_quality=MockFaceQualityAnalyzer(),
            liveness=MockLivenessProvider(),
            recognition=MockRecognitionProvider(),
            evidence_engine=MockEvidenceEngine(),
            attendance_engine=MockAttendanceEngine(),
            visualization=MockVisualizationProvider(),
            metrics=metrics,
            temporal_provider=temporal_provider,
        )

        pipeline.initialize()
        assert pipeline.is_initialized
        assert temporal_provider.is_initialized

        t0 = datetime(2026, 9, 10, 10, 0, 0, tzinfo=timezone.utc)

        # Process frames in a loop
        results = []
        for i in range(8):
            face_detector.face_x = 100.0 + (i % 3) * 2.0
            face_detector.face_y = 100.0 + (i % 2) * 1.5
            frame = Frame(
                image=np.zeros((480, 640, 3), dtype=np.uint8),
                timestamp=t0 + timedelta(milliseconds=i * 100),
                sequence_number=i,
                source_id="cam_test",
            )
            res = pipeline.process_frame(frame)
            results.append(res)

        # Initial frames should produce temporal observation in COLLECTING state
        assert len(results[0].temporal_observations) == 1
        assert results[0].temporal_observations[0].state == TemporalLivenessState.COLLECTING

        # After accumulating observations, temporal observations should reach TEMPORAL_LIVE
        last_res = results[-1]
        assert len(last_res.temporal_observations) == 1
        last_temporal = last_res.temporal_observations[0]
        assert last_temporal.state == TemporalLivenessState.TEMPORAL_LIVE
        assert last_temporal.observation_count >= 5

        # Security statuses should reflect the verified live state
        assert len(last_res.security_statuses) >= 1
        live_sec = next(s for s in last_res.security_statuses if s.track_id == TrackId(1))
        assert live_sec.security_state == DetectionSecurityState.LIVE

        # Test track removal: clear tracker tracks
        tracker.tracks = []
        frame_after = Frame(
            image=np.zeros((480, 640, 3), dtype=np.uint8),
            timestamp=t0 + timedelta(seconds=2),
            sequence_number=9,
            source_id="cam_test",
        )
        res_empty = pipeline.process_frame(frame_after)
        # Track 1 should now be expired in temporal provider
        assert TrackId(1) not in temporal_provider._buffer.active_track_ids()

        pipeline.shutdown()
        assert not pipeline.is_initialized
        assert not temporal_provider.is_initialized

    def test_pipeline_with_standalone_faces_without_person_tracks(self) -> None:
        """Verify fallback tracking and temporal liveness when YOLO detects 0 persons (e.g. close-up webcam)."""
        config = AppConfig()
        temporal_config = TemporalLivenessConfig(
            min_observations=5,
            consecutive_live_required=2,
            sampling_interval_ms=10.0,
            window_duration_seconds=5.0,
        )
        temporal_provider = TemporalLivenessProvider(config=temporal_config)
        metrics = MetricsCollector()

        class StandaloneFaceDetector(MockFaceDetector):
            def __init__(self) -> None:
                super().__init__()
                self.face_x = 120.0
                self.face_y = 120.0

            def detect(self, frame, regions=None):
                return [
                    FaceDetection(
                        bbox=BoundingBox(
                            x1=self.face_x - 30,
                            y1=self.face_y - 30,
                            x2=self.face_x + 30,
                            y2=self.face_y + 30,
                        ),
                        confidence=0.95,
                        track_id=None,  # No person track assigned
                    )
                ]

        class EmptyTracker(MockTracker):
            def update(self, detections, frame):
                return []  # 0 persons detected

        face_detector = StandaloneFaceDetector()
        tracker = EmptyTracker()

        pipeline = Pipeline(
            config=config,
            camera=MockCameraProvider(),
            detector=MockPersonDetector(),
            tracker=tracker,
            face_detector=face_detector,
            face_quality=MockFaceQualityAnalyzer(),
            liveness=MockLivenessProvider(),
            recognition=MockRecognitionProvider(),
            evidence_engine=MockEvidenceEngine(),
            attendance_engine=MockAttendanceEngine(),
            visualization=MockVisualizationProvider(),
            metrics=metrics,
            temporal_provider=temporal_provider,
        )

        pipeline.initialize()
        t0 = datetime(2026, 9, 10, 10, 0, 0, tzinfo=timezone.utc)

        results = []
        for i in range(8):
            face_detector.face_x = 120.0 + (i % 3) * 2.0
            face_detector.face_y = 120.0 + (i % 2) * 1.5
            frame = Frame(
                image=np.zeros((480, 640, 3), dtype=np.uint8),
                timestamp=t0 + timedelta(milliseconds=i * 100),
                sequence_number=i,
                source_id="webcam_close_up",
            )
            res = pipeline.process_frame(frame)
            results.append(res)

        # In cycle 0, face should receive fallback track ID and start COLLECTING
        assert len(results[0].faces) == 1
        assert results[0].faces[0].track_id is not None
        assigned_id = results[0].faces[0].track_id
        assert len(results[0].temporal_observations) == 1
        assert results[0].temporal_observations[0].track_id == assigned_id
        assert results[0].temporal_observations[0].state == TemporalLivenessState.COLLECTING

        # In last cycle, observations should reach TEMPORAL_LIVE
        last_res = results[-1]
        assert len(last_res.faces) == 1
        assert last_res.faces[0].track_id == assigned_id
        assert len(last_res.temporal_observations) == 1
        assert last_res.temporal_observations[0].state == TemporalLivenessState.TEMPORAL_LIVE

        # Security status should resolve to LIVE for the standalone face
        assert len(last_res.security_statuses) >= 1
        face_sec = next(s for s in last_res.security_statuses if s.track_id == assigned_id)
        assert face_sec.security_state == DetectionSecurityState.LIVE

        pipeline.shutdown()
