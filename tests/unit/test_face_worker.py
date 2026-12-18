"""Unit tests for FaceWorker background daemon."""

import time
from datetime import datetime, timezone
import numpy as np
import pytest

from app.camera.buffer import LatestFrameBuffer
from app.core.contracts import BoundingBox, Frame, PersonTrack, TrackingResult
from app.core.types import TrackState
from app.face.buffer import LatestFaceBuffer
from app.face.worker import FaceWorker
from app.tracking.buffer import LatestTrackingBuffer
from mocks.providers import MockFaceDetector, MockFaceQualityAnalyzer


def test_face_worker_execution():
    detector = MockFaceDetector()
    detector.initialize()
    quality = MockFaceQualityAnalyzer()

    tracking_buf = LatestTrackingBuffer()
    frame_buf = LatestFrameBuffer()
    face_buf = LatestFaceBuffer()

    worker = FaceWorker(
        face_detector=detector,
        quality_analyzer=quality,
        face_buffer=face_buf,
        source_id="test_cam",
    )

    worker.start(tracking_buffer=tracking_buf, frame_buffer=frame_buf)
    assert worker.is_running is True

    # Put a frame and tracking result
    frame = Frame(
        image=np.ones((480, 640, 3), dtype=np.uint8) * 128,
        sequence_number=1,
        timestamp=datetime.now(timezone.utc),
    )
    frame_buf.put(frame)

    track = PersonTrack(
        track_id=1,
        bbox=BoundingBox(x1=100, y1=100, x2=200, y2=400),
        track_state=TrackState.CONFIRMED,
    )
    tracking_res = TrackingResult(
        frame_id=1,
        timestamp=frame.timestamp,
        tracks=[track],
    )
    tracking_buf.put(tracking_res)

    # Wait for face worker to process
    res = face_buf.get(timeout=2.0)
    assert res is not None
    assert res.frame_id == 1
    assert len(res.observations) >= 1
    assert res.observations[0].track_id == 1
    assert res.observations[0].quality is not None
    assert res.observations[0].quality.is_usable is True

    worker.stop(timeout=1.0)
    assert worker.is_running is False
