"""Unit tests for 7-dimension face quality assessment engine."""

from datetime import datetime, timezone

import cv2
import numpy as np
import pytest

from app.config.schema import FaceQualityConfig
from app.core.contracts import BoundingBox, FaceDetection, Frame, Landmark
from app.core.types import BlurState, ExposureState, FaceQualityLevel, PoseState
from app.face.quality import DefaultFaceQualityAnalyzer


def _create_synthetic_face_frame(
    blur: bool = False,
    dark: bool = False,
    bright: bool = False,
    size: int = 120,
) -> tuple[Frame, FaceDetection]:
    """Create a synthetic test frame with a textured face patch."""
    frame_h, frame_w = 480, 640
    img = np.ones((frame_h, frame_w, 3), dtype=np.uint8) * 128

    # Create face patch with texture (checkerboard for sharpness)
    patch = np.zeros((size, size, 3), dtype=np.uint8)
    for y in range(size):
        for x in range(size):
            if ((x // 8) + (y // 8)) % 2 == 0:
                patch[y, x] = [180, 160, 140]
            else:
                patch[y, x] = [140, 120, 100]

    if blur:
        patch = cv2.GaussianBlur(patch, (25, 25), 10.0)
    if dark:
        patch = (patch * 0.15).astype(np.uint8)
    if bright:
        patch = np.clip(patch.astype(np.int32) + 100, 0, 255).astype(np.uint8)

    fx1, fy1 = 100, 100
    fx2, fy2 = fx1 + size, fy1 + size
    img[fy1:fy2, fx1:fx2] = patch

    frame = Frame(
        image=img,
        sequence_number=1,
        timestamp=datetime.now(timezone.utc),
        source_id="test_cam",
    )

    landmarks = [
        Landmark(x=fx1 + size * 0.3, y=fy1 + size * 0.35, name="left_eye"),
        Landmark(x=fx1 + size * 0.7, y=fy1 + size * 0.35, name="right_eye"),
        Landmark(x=fx1 + size * 0.5, y=fy1 + size * 0.55, name="nose"),
        Landmark(x=fx1 + size * 0.35, y=fy1 + size * 0.75, name="left_mouth"),
        Landmark(x=fx1 + size * 0.65, y=fy1 + size * 0.75, name="right_mouth"),
    ]

    det = FaceDetection(
        bbox=BoundingBox(x1=float(fx1), y1=float(fy1), x2=float(fx2), y2=float(fy2)),
        confidence=0.95,
        landmarks=landmarks,
        track_id=1,
    )
    return frame, det


def test_high_quality_face():
    frame, face = _create_synthetic_face_frame(size=120)
    analyzer = DefaultFaceQualityAnalyzer()
    res = analyzer.analyze_result(face, frame)

    assert res.is_usable is True
    assert res.overall_score >= 0.5
    assert res.blur_state == BlurState.SHARP
    assert res.exposure_state == ExposureState.WELL_EXPOSED
    assert res.pose_state == PoseState.FRONTAL


def test_blurry_face_rejected():
    frame, face = _create_synthetic_face_frame(blur=True, size=120)
    analyzer = DefaultFaceQualityAnalyzer()
    res = analyzer.analyze_result(face, frame)

    assert res.is_usable is False
    assert res.blur_state == BlurState.SEVERE_BLUR
    assert res.sharpness < 50.0


def test_dark_face_rejected():
    frame, face = _create_synthetic_face_frame(dark=True, size=120)
    analyzer = DefaultFaceQualityAnalyzer()
    res = analyzer.analyze_result(face, frame)

    assert res.is_usable is False
    assert res.exposure_state == ExposureState.UNDEREXPOSED


def test_too_small_face_rejected():
    # Face size 32px is below default min_face_size of 48px
    frame, face = _create_synthetic_face_frame(size=32)
    analyzer = DefaultFaceQualityAnalyzer(FaceQualityConfig(min_face_size=48))
    res = analyzer.analyze_result(face, frame)

    assert res.is_usable is False


def test_extreme_pose_rejected():
    frame, face = _create_synthetic_face_frame(size=120)
    # Put nose way off to the side -> extreme yaw
    face_extreme = FaceDetection(
        bbox=face.bbox,
        confidence=face.confidence,
        landmarks=[
            Landmark(x=face.bbox.x1 + 10, y=face.bbox.y1 + 40, name="left_eye"),
            Landmark(x=face.bbox.x1 + 90, y=face.bbox.y1 + 40, name="right_eye"),
            Landmark(x=face.bbox.x1 + 5, y=face.bbox.y1 + 65, name="nose"),
            Landmark(x=face.bbox.x1 + 15, y=face.bbox.y1 + 90, name="left_mouth"),
            Landmark(x=face.bbox.x1 + 80, y=face.bbox.y1 + 90, name="right_mouth"),
        ],
        track_id=1,
    )
    analyzer = DefaultFaceQualityAnalyzer(FaceQualityConfig(max_yaw=25.0))
    res = analyzer.analyze_result(face_extreme, frame)

    assert res.is_usable is False
    assert abs(res.yaw) > 25.0


def test_empty_frame_safety():
    empty_frame = Frame(
        image=np.empty((0, 0, 3), dtype=np.uint8),
        sequence_number=1,
        timestamp=datetime.now(timezone.utc),
    )
    face = FaceDetection(bbox=BoundingBox(x1=0, y1=0, x2=10, y2=10), confidence=0.9)
    analyzer = DefaultFaceQualityAnalyzer()
    res = analyzer.analyze_result(face, empty_frame)
    assert res.is_usable is False
    assert res.overall_score == 0.0
