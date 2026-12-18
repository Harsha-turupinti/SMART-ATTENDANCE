"""Unit tests for Pydantic data contracts."""

from datetime import datetime, timezone

import numpy as np
import pytest
from pydantic import ValidationError

from app.core.contracts import (
    AttendanceEvent,
    BoundingBox,
    CameraStatus,
    Evidence,
    FaceDetection,
    FaceQuality,
    Frame,
    Landmark,
    LivenessResult,
    LivenessSignal,
    PersonDetection,
    PipelineMetrics,
    RecognitionCandidate,
    RecognitionResult,
    Track,
)
from app.core.types import (
    AttackType,
    AttendanceStatus,
    FaceQualityLevel,
    LivenessState,
    PersonState,
    SignalName,
    StudentId,
    TrackId,
)


class TestBoundingBox:
    def test_creation(self) -> None:
        bbox = BoundingBox(x1=10.0, y1=20.0, x2=100.0, y2=200.0)
        assert bbox.width == 90.0
        assert bbox.height == 180.0

    def test_area(self) -> None:
        bbox = BoundingBox(x1=0.0, y1=0.0, x2=10.0, y2=10.0)
        assert bbox.area == 100.0

    def test_center(self) -> None:
        bbox = BoundingBox(x1=0.0, y1=0.0, x2=100.0, y2=200.0)
        cx, cy = bbox.center
        assert cx == 50.0
        assert cy == 100.0

    def test_is_frozen(self) -> None:
        bbox = BoundingBox(x1=0.0, y1=0.0, x2=10.0, y2=10.0)
        with pytest.raises(ValidationError):
            bbox.x1 = 5.0  # type: ignore[misc]

    def test_extra_fields_rejected(self) -> None:
        with pytest.raises(ValidationError):
            BoundingBox(x1=0.0, y1=0.0, x2=10.0, y2=10.0, z=5.0)  # type: ignore[call-arg]


class TestFrame:
    def test_creation(self) -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        frame = Frame(
            image=img,
            timestamp=datetime.now(timezone.utc),
            sequence_number=0,
        )
        assert frame.source_id == "default"
        assert frame.sequence_number == 0

    def test_negative_sequence_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Frame(
                image=np.zeros((10, 10, 3), dtype=np.uint8),
                timestamp=datetime.now(timezone.utc),
                sequence_number=-1,
            )


class TestPersonDetection:
    def test_creation(self) -> None:
        det = PersonDetection(
            bbox=BoundingBox(x1=0.0, y1=0.0, x2=100.0, y2=200.0),
            confidence=0.95,
        )
        assert det.class_id == 0
        assert det.confidence == 0.95

    def test_confidence_range(self) -> None:
        with pytest.raises(ValidationError):
            PersonDetection(
                bbox=BoundingBox(x1=0.0, y1=0.0, x2=10.0, y2=10.0),
                confidence=1.5,
            )

    def test_confidence_below_zero(self) -> None:
        with pytest.raises(ValidationError):
            PersonDetection(
                bbox=BoundingBox(x1=0.0, y1=0.0, x2=10.0, y2=10.0),
                confidence=-0.1,
            )


class TestTrack:
    def test_track_id_type(self) -> None:
        track = Track(
            track_id=TrackId(42),
            bbox=BoundingBox(x1=0.0, y1=0.0, x2=10.0, y2=10.0),
        )
        assert track.track_id == 42

    def test_default_state_is_new(self) -> None:
        track = Track(
            track_id=TrackId(1),
            bbox=BoundingBox(x1=0.0, y1=0.0, x2=10.0, y2=10.0),
        )
        assert track.state == PersonState.NEW


class TestFaceDetection:
    def test_with_landmarks(self) -> None:
        face = FaceDetection(
            bbox=BoundingBox(x1=10.0, y1=20.0, x2=60.0, y2=80.0),
            confidence=0.92,
            landmarks=[
                Landmark(x=20.0, y=30.0),
                Landmark(x=50.0, y=30.0),
                Landmark(x=35.0, y=50.0),
                Landmark(x=25.0, y=65.0),
                Landmark(x=45.0, y=65.0),
            ],
            track_id=TrackId(1),
        )
        assert len(face.landmarks) == 5
        assert face.track_id == 1

    def test_without_landmarks(self) -> None:
        face = FaceDetection(
            bbox=BoundingBox(x1=10.0, y1=20.0, x2=60.0, y2=80.0),
            confidence=0.8,
        )
        assert face.landmarks is None
        assert face.track_id is None


class TestFaceQuality:
    def test_usable_face(self) -> None:
        q = FaceQuality(
            score=0.9,
            level=FaceQualityLevel.HIGH,
            is_usable=True,
            sharpness=0.95,
        )
        assert q.is_usable is True
        assert q.level == FaceQualityLevel.HIGH

    def test_unusable_face(self) -> None:
        q = FaceQuality(score=0.1, level=FaceQualityLevel.UNUSABLE)
        assert q.is_usable is False


class TestLivenessSignal:
    def test_creation(self) -> None:
        signal = LivenessSignal(
            signal_name=SignalName.PASSIVE_PAD,
            score=0.95,
            confidence=0.9,
            is_live=True,
        )
        assert signal.attack_type == AttackType.NONE

    def test_spoof_signal(self) -> None:
        signal = LivenessSignal(
            signal_name=SignalName.TEXTURE,
            score=0.1,
            confidence=0.8,
            is_live=False,
            attack_type=AttackType.PRINT,
        )
        assert signal.is_live is False
        assert signal.attack_type == AttackType.PRINT


class TestLivenessResult:
    def test_live_result(self) -> None:
        result = LivenessResult(
            state=LivenessState.LIVE,
            score=0.9,
            confidence=0.85,
            attack_suspected=False,
        )
        assert result.state == LivenessState.LIVE
        assert result.attack_suspected is False

    def test_spoof_result(self) -> None:
        result = LivenessResult(
            state=LivenessState.SPOOF,
            score=0.1,
            confidence=0.9,
            attack_suspected=True,
            attack_type=AttackType.REPLAY,
            reason="Screen artifacts detected",
        )
        assert result.attack_suspected is True
        assert result.attack_type == AttackType.REPLAY


class TestRecognitionResult:
    def test_unrecognized(self) -> None:
        result = RecognitionResult()
        assert result.student_id is None
        assert result.is_recognized is False

    def test_recognized(self) -> None:
        result = RecognitionResult(
            student_id=StudentId("STU_001"),
            similarity=0.85,
            margin=0.2,
            confidence=0.9,
            is_recognized=True,
            candidates=[
                RecognitionCandidate(
                    student_id=StudentId("STU_001"),
                    similarity=0.85,
                    rank=1,
                ),
                RecognitionCandidate(
                    student_id=StudentId("STU_002"),
                    similarity=0.65,
                    rank=2,
                ),
            ],
        )
        assert result.is_recognized is True
        assert len(result.candidates) == 2
        assert result.margin == 0.2


class TestEvidence:
    def test_insufficient(self) -> None:
        ev = Evidence(
            track_id=TrackId(1),
            overall_score=0.2,
            is_sufficient=False,
        )
        assert ev.is_sufficient is False

    def test_sufficient(self) -> None:
        ev = Evidence(
            track_id=TrackId(1),
            student_id=StudentId("STU_001"),
            identity_score=0.9,
            liveness_score=0.85,
            quality_score=0.8,
            overall_score=0.85,
            is_sufficient=True,
        )
        assert ev.is_sufficient is True
        assert ev.student_id == "STU_001"


class TestAttendanceEvent:
    def test_present(self) -> None:
        event = AttendanceEvent(
            student_id=StudentId("STU_001"),
            status=AttendanceStatus.PRESENT,
            session_id="session_1",
        )
        assert event.status == AttendanceStatus.PRESENT

    def test_review_required(self) -> None:
        event = AttendanceEvent(
            status=AttendanceStatus.REVIEW_REQUIRED,
        )
        assert event.student_id is None
        assert event.status == AttendanceStatus.REVIEW_REQUIRED


class TestPipelineMetrics:
    def test_default_zeros(self) -> None:
        m = PipelineMetrics()
        assert m.capture_fps == 0.0
        assert m.frames_processed == 0
        assert m.frames_dropped == 0


class TestCameraStatus:
    def test_disconnected(self) -> None:
        s = CameraStatus()
        assert s.is_connected is False
        assert s.fps == 0.0
