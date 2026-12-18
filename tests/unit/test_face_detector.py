"""Unit tests for SCRFD and YuNet face detector adapters."""

from datetime import datetime, timezone
import os
import numpy as np
import pytest

from app.config.schema import FaceDetectorConfig
from app.core.contracts import BoundingBox, Frame, PersonTrack
from app.core.types import TrackState
from app.face.scrfd_detector import ScrfdFaceDetector
from app.face.yunet_detector import YunetFaceDetector


def test_scrfd_detector_lifecycle():
    cfg = FaceDetectorConfig(provider="scrfd", model="buffalo_sc", device="cpu")
    detector = ScrfdFaceDetector(config=cfg)
    assert not detector.is_initialized

    detector.initialize()
    assert detector.is_initialized
    assert "SCRFD" in detector.model_name

    # Blank frame
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    frame = Frame(image=blank, sequence_number=1, timestamp=datetime.now(timezone.utc))

    # Detect full-frame
    detections = detector.detect(frame)
    assert isinstance(detections, list)

    # Detect with region
    track = PersonTrack(
        track_id=1,
        bbox=BoundingBox(x1=50, y1=50, x2=200, y2=350),
        track_state=TrackState.CONFIRMED,
    )
    detections_roi = detector.detect(frame, regions=[track])
    assert isinstance(detections_roi, list)

    # detect_with_result
    res = detector.detect_with_result(frame, regions=[track])
    assert res.frame_id == 1
    assert res.latency_ms >= 0.0

    detector.shutdown()
    assert not detector.is_initialized


def test_yunet_missing_model_raises():
    cfg = FaceDetectorConfig(provider="yunet", model="non_existent_yunet_model.onnx")
    detector = YunetFaceDetector(config=cfg)
    with pytest.raises(FileNotFoundError):
        detector.initialize()
