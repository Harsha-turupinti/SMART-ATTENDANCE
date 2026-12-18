"""Unit tests for Phase 4 Face data contracts."""

from datetime import datetime, timezone

import pytest

from app.core.contracts import (
    BoundingBox,
    FaceAnalysisResult,
    FaceDetection,
    FaceObservation,
    FaceQualityResult,
    Landmark,
)
from app.core.types import (
    BlurState,
    ExposureState,
    FaceProcessingStatus,
    FaceQualityLevel,
    PoseState,
)


def test_landmark_creation():
    lm = Landmark(x=100.0, y=150.0, name="left_eye", score=0.98)
    assert lm.x == 100.0
    assert lm.y == 150.0
    assert lm.name == "left_eye"
    assert lm.score == 0.98
    assert lm.as_tuple == (100.0, 150.0)


def test_face_detection_contract():
    bbox = BoundingBox(x1=50.0, y1=60.0, x2=150.0, y2=180.0)
    landmarks = [
        Landmark(x=75.0, y=100.0, name="left_eye"),
        Landmark(x=125.0, y=100.0, name="right_eye"),
        Landmark(x=100.0, y=125.0, name="nose"),
        Landmark(x=80.0, y=150.0, name="left_mouth"),
        Landmark(x=120.0, y=150.0, name="right_mouth"),
    ]
    face = FaceDetection(
        bbox=bbox,
        confidence=0.95,
        landmarks=landmarks,
        track_id=42,
    )
    assert face.width == 100.0
    assert face.height == 120.0
    assert face.area == 12000.0
    assert face.center == (100.0, 120.0)
    assert face.track_id == 42
    assert face.landmarks_5point is not None
    assert len(face.landmarks_5point) == 5
    assert face.landmarks_5point[0] == (75.0, 100.0)


def test_face_quality_result_contract():
    q = FaceQualityResult(
        score=0.85,
        level=FaceQualityLevel.GOOD,
        sharpness=120.0,
        blur_state=BlurState.GOOD,
        brightness=135.0,
        exposure_state=ExposureState.ACCEPTABLE,
        yaw=5.0,
        pitch=-2.0,
        roll=1.0,
        pose_state=PoseState.FRONTAL,
        face_size=12000.0,
        occlusion_score=0.05,
        landmarks_valid=True,
        is_usable=True,
        ready_for_liveness=True,
        ready_for_recognition=True,
        flags=[],
    )
    assert q.overall_score == 0.85
    assert q.is_usable is True
    assert q.pose_score > 0.9

    # Legacy conversion
    legacy = q.to_legacy_quality()
    assert legacy.score == 0.85
    assert legacy.is_usable is True


def test_face_observation_contract():
    now = datetime.now(timezone.utc)
    bbox = BoundingBox(x1=50.0, y1=60.0, x2=150.0, y2=180.0)
    q = FaceQualityResult(
        score=0.85,
        level=FaceQualityLevel.GOOD,
        sharpness=120.0,
        blur_state=BlurState.GOOD,
        brightness=135.0,
        exposure_state=ExposureState.ACCEPTABLE,
        is_usable=True,
    )
    obs = FaceObservation(
        track_id=7,
        frame_id=10,
        timestamp=now,
        bbox=bbox,
        confidence=0.94,
        quality=q,
    )
    assert obs.track_id == 7
    assert obs.frame_id == 10
    assert obs.is_usable is True
    assert obs.bbox.width == 100.0
    assert obs.face_size == (100.0, 120.0)

    # Conversion to FaceDetection
    det = obs.to_face_detection()
    assert det.track_id == 7
    assert det.confidence == 0.94
    assert det.bbox == bbox


def test_face_analysis_result_contract():
    now = datetime.now(timezone.utc)
    bbox = BoundingBox(x1=50.0, y1=60.0, x2=150.0, y2=180.0)
    q_usable = FaceQualityResult(score=0.88, level=FaceQualityLevel.EXCELLENT, is_usable=True)
    q_unusable = FaceQualityResult(score=0.20, level=FaceQualityLevel.UNUSABLE, is_usable=False)

    obs1 = FaceObservation(track_id=1, bbox=bbox, quality=q_usable, timestamp=now)
    obs2 = FaceObservation(track_id=2, bbox=bbox, quality=q_unusable, timestamp=now)

    res = FaceAnalysisResult(
        frame_id=100,
        timestamp=now,
        observations=[obs1, obs2],
        inference_ms=12.5,
        quality_ms=3.5,
        total_ms=16.0,
        tracks_processed=2,
    )
    assert res.frame_id == 100
    assert res.faces_detected == 2
    assert res.usable_faces_count == 1
    assert len(res.usable_observations) == 1
    assert res.usable_observations[0].track_id == 1
    assert len(res.faces) == 2
    assert res.latency_ms == 16.0
