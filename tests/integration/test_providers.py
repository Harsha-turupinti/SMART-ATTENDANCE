"""Integration tests for provider lifecycle and interface compliance."""

from datetime import datetime, timezone

import numpy as np
import pytest

from app.core.contracts import (
    BoundingBox,
    FaceDetection,
    FaceQuality,
    Frame,
    Landmark,
    PersonDetection,
    Track,
)
from app.core.types import (
    FaceQualityLevel,
    LivenessState,
    PersonState,
    TrackId,
)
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


def _make_frame() -> Frame:
    return Frame(
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        timestamp=datetime.now(timezone.utc),
        sequence_number=1,
        source_id="test",
    )


class TestCameraProviderLifecycle:
    """Test MockCameraProvider follows the interface contract."""

    def test_initialize_and_read(self) -> None:
        cam = MockCameraProvider()
        assert cam.is_opened is False
        cam.initialize()
        assert cam.is_opened is True
        frame = cam.read_frame()
        assert frame is not None
        assert frame.sequence_number == 1
        assert frame.source_id == "mock_camera"

    def test_read_before_init_returns_none(self) -> None:
        cam = MockCameraProvider()
        assert cam.read_frame() is None

    def test_shutdown(self) -> None:
        cam = MockCameraProvider()
        cam.initialize()
        cam.shutdown()
        assert cam.is_opened is False

    def test_status(self) -> None:
        cam = MockCameraProvider()
        cam.initialize()
        cam.read_frame()
        status = cam.get_status()
        assert status.is_connected is True
        assert status.frames_captured == 1


class TestDetectorLifecycle:
    def test_detect_returns_detections(self) -> None:
        det = MockPersonDetector(num_detections=3)
        det.initialize()
        frame = _make_frame()
        detections = det.detect(frame)
        assert len(detections) == 3
        for d in detections:
            assert isinstance(d, PersonDetection)
            assert d.confidence >= 0.0
            assert d.class_id == 0

    def test_detect_before_init_returns_empty(self) -> None:
        det = MockPersonDetector()
        assert det.detect(_make_frame()) == []


class TestTrackerLifecycle:
    def test_update_assigns_track_ids(self) -> None:
        tracker = MockTracker()
        tracker.initialize()
        detections = [
            PersonDetection(
                bbox=BoundingBox(x1=0, y1=0, x2=100, y2=200),
                confidence=0.9,
            ),
            PersonDetection(
                bbox=BoundingBox(x1=200, y1=0, x2=300, y2=200),
                confidence=0.85,
            ),
        ]
        tracks = tracker.update(detections, _make_frame())
        assert len(tracks) == 2
        assert tracks[0].track_id != tracks[1].track_id

    def test_reset(self) -> None:
        tracker = MockTracker()
        tracker.initialize()
        tracker.reset()
        # After reset, IDs should restart
        det = [PersonDetection(
            bbox=BoundingBox(x1=0, y1=0, x2=10, y2=10),
            confidence=0.9,
        )]
        tracks = tracker.update(det, _make_frame())
        assert tracks[0].track_id == TrackId(1)


class TestFaceDetectorLifecycle:
    def test_detect_faces_in_tracks(self) -> None:
        fd = MockFaceDetector()
        fd.initialize()
        track = Track(
            track_id=TrackId(1),
            bbox=BoundingBox(x1=100, y1=50, x2=250, y2=400),
            confidence=0.9,
            state=PersonState.TRACKING,
        )
        frame = _make_frame()
        faces = fd.detect(frame, regions=[track])
        assert len(faces) == 1
        assert faces[0].track_id == TrackId(1)
        assert faces[0].landmarks is not None
        assert len(faces[0].landmarks) == 5

    def test_detect_no_regions_returns_empty(self) -> None:
        fd = MockFaceDetector()
        fd.initialize()
        assert fd.detect(_make_frame()) == []


class TestQualityAnalyzer:
    def test_analyze_returns_quality(self) -> None:
        qa = MockFaceQualityAnalyzer()
        face = FaceDetection(
            bbox=BoundingBox(x1=10, y1=10, x2=90, y2=90),
            confidence=0.9,
        )
        quality = qa.analyze(face, _make_frame())
        assert quality.is_usable is True
        assert quality.score > 0.0


class TestLivenessProviderLifecycle:
    def test_evaluate_returns_result(self) -> None:
        lp = MockLivenessProvider()
        lp.initialize()
        face = FaceDetection(
            bbox=BoundingBox(x1=10, y1=10, x2=90, y2=90),
            confidence=0.9,
            track_id=TrackId(1),
        )
        quality = FaceQuality(
            score=0.8,
            level=FaceQualityLevel.HIGH,
            is_usable=True,
        )
        result = lp.evaluate(face, _make_frame(), quality)
        assert result.state == LivenessState.LIVE
        assert result.attack_suspected is False
        assert len(result.signals) >= 1


class TestRecognitionProviderLifecycle:
    def test_recognize_returns_unrecognized(self) -> None:
        rp = MockRecognitionProvider()
        rp.initialize()
        face = FaceDetection(
            bbox=BoundingBox(x1=10, y1=10, x2=90, y2=90),
            confidence=0.9,
        )
        quality = FaceQuality(
            score=0.8,
            level=FaceQualityLevel.HIGH,
            is_usable=True,
        )
        result = rp.recognize(face, _make_frame(), quality)
        assert result.is_recognized is False
        assert result.student_id is None


class TestEvidenceEngine:
    def test_evaluate_returns_evidence(self) -> None:
        ee = MockEvidenceEngine()
        track = Track(
            track_id=TrackId(1),
            bbox=BoundingBox(x1=0, y1=0, x2=100, y2=200),
        )
        evidence = ee.evaluate(track, None, None, None)
        assert evidence.track_id == TrackId(1)
        assert evidence.is_sufficient is False  # Mock returns insufficient


class TestAttendanceEngine:
    def test_insufficient_evidence_no_event(self) -> None:
        ae = MockAttendanceEngine()
        ae.initialize()
        from app.core.contracts import Evidence
        evidence = Evidence(
            track_id=TrackId(1),
            is_sufficient=False,
        )
        event = ae.process_evidence(evidence)
        assert event is None
        assert len(ae.get_session_results()) == 0
