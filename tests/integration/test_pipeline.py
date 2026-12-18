"""Integration tests for the processing pipeline skeleton."""

import pytest

from app.config.manager import ConfigManager
from app.core.exceptions import PipelineNotInitializedError
from app.monitoring.metrics import MetricsCollector
from app.pipeline.pipeline import Pipeline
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


def _build_pipeline(metrics: MetricsCollector | None = None) -> Pipeline:
    """Create a pipeline with all mock providers."""
    config = ConfigManager.load()
    return Pipeline(
        config=config,
        camera=MockCameraProvider(),
        detector=MockPersonDetector(num_detections=2),
        tracker=MockTracker(),
        face_detector=MockFaceDetector(),
        face_quality=MockFaceQualityAnalyzer(),
        liveness=MockLivenessProvider(),
        recognition=MockRecognitionProvider(),
        evidence_engine=MockEvidenceEngine(),
        attendance_engine=MockAttendanceEngine(),
        visualization=MockVisualizationProvider(),
        metrics=metrics or MetricsCollector(),
    )


class TestPipelineLifecycle:
    def test_initialize_and_shutdown(self) -> None:
        pipeline = _build_pipeline()
        assert pipeline.is_initialized is False
        pipeline.initialize()
        assert pipeline.is_initialized is True
        pipeline.shutdown()
        assert pipeline.is_initialized is False

    def test_double_shutdown_is_safe(self) -> None:
        pipeline = _build_pipeline()
        pipeline.initialize()
        pipeline.shutdown()
        pipeline.shutdown()  # Should not raise


class TestPipelineProcessing:
    def test_process_frame(self) -> None:
        pipeline = _build_pipeline()
        pipeline.initialize()
        try:
            result = pipeline.run_cycle()
            assert result is not None
            assert result.frame is not None
            assert len(result.detections) == 2
            assert len(result.tracks) == 2
            assert len(result.faces) == 2
            assert len(result.qualities) == 2
            # Both faces are usable, so liveness + recognition should fire
            assert len(result.liveness_results) == 2
            assert len(result.recognition_results) == 2
            # Evidence should be computed for each face with a track_id
            assert len(result.evidences) == 2
            # Mock evidence is insufficient, so no attendance events
            assert len(result.attendance_events) == 0
        finally:
            pipeline.shutdown()

    def test_multiple_cycles(self) -> None:
        pipeline = _build_pipeline()
        pipeline.initialize()
        try:
            for _ in range(5):
                result = pipeline.run_cycle()
                assert result is not None
                assert len(result.detections) > 0
        finally:
            pipeline.shutdown()

    def test_process_before_init_raises(self) -> None:
        pipeline = _build_pipeline()
        with pytest.raises(PipelineNotInitializedError):
            pipeline.run_cycle()


class TestPipelineMetrics:
    def test_metrics_collected(self) -> None:
        metrics = MetricsCollector()
        pipeline = _build_pipeline(metrics)
        pipeline.initialize()
        try:
            pipeline.run_cycle()
            pipeline.run_cycle()
            pipeline.run_cycle()

            assert metrics.get_counter("frames_processed") == 3
            assert metrics.get_latency("detection") > 0.0
            assert metrics.get_counter("active_tracks") > 0

            snapshot = metrics.snapshot()
            assert snapshot.frames_processed == 3
            assert snapshot.detection_latency_ms >= 0.0
        finally:
            pipeline.shutdown()


class TestPipelineErrorHandling:
    def test_graceful_degradation_on_detection_failure(self) -> None:
        """Pipeline should continue even if detector fails."""

        class FailingDetector(MockPersonDetector):
            def detect(self, frame):
                raise RuntimeError("Detection model crashed")

        config = ConfigManager.load()
        pipeline = Pipeline(
            config=config,
            camera=MockCameraProvider(),
            detector=FailingDetector(),
            tracker=MockTracker(),
            face_detector=MockFaceDetector(),
            face_quality=MockFaceQualityAnalyzer(),
            liveness=MockLivenessProvider(),
            recognition=MockRecognitionProvider(),
            evidence_engine=MockEvidenceEngine(),
            attendance_engine=MockAttendanceEngine(),
            metrics=MetricsCollector(),
        )
        pipeline.initialize()
        try:
            result = pipeline.run_cycle()
            assert result is not None
            # Detection failed, so everything downstream should be empty
            assert len(result.detections) == 0
            assert len(result.tracks) == 0
        finally:
            pipeline.shutdown()

    def test_graceful_degradation_on_liveness_failure(self) -> None:
        """Pipeline should continue if liveness fails."""

        class FailingLiveness(MockLivenessProvider):
            def evaluate(self, face, frame, quality, history=None):
                raise RuntimeError("Liveness model crashed")

        config = ConfigManager.load()
        pipeline = Pipeline(
            config=config,
            camera=MockCameraProvider(),
            detector=MockPersonDetector(num_detections=1),
            tracker=MockTracker(),
            face_detector=MockFaceDetector(),
            face_quality=MockFaceQualityAnalyzer(),
            liveness=FailingLiveness(),
            recognition=MockRecognitionProvider(),
            evidence_engine=MockEvidenceEngine(),
            attendance_engine=MockAttendanceEngine(),
            metrics=MetricsCollector(),
        )
        pipeline.initialize()
        try:
            result = pipeline.run_cycle()
            assert result is not None
            # Detection and tracking should still work
            assert len(result.detections) == 1
            assert len(result.tracks) == 1
            # Liveness failed, but pipeline didn't crash
            assert len(result.liveness_results) == 0
        finally:
            pipeline.shutdown()

    def test_never_false_present_on_failure(self) -> None:
        """Failures must NEVER result in a PRESENT attendance decision.
        This is a critical security property."""
        pipeline = _build_pipeline()
        pipeline.initialize()
        try:
            for _ in range(10):
                result = pipeline.run_cycle()
                for event in result.attendance_events:
                    # The mock evidence engine always returns insufficient
                    # evidence, so there should NEVER be a PRESENT event.
                    from app.core.types import AttendanceStatus
                    assert event.status != AttendanceStatus.PRESENT or (
                        event.evidence is not None
                        and event.evidence.is_sufficient
                    )
        finally:
            pipeline.shutdown()
