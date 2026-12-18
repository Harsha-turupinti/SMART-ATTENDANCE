"""Integration test for detection -> tracking pipeline integration."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from app.camera.buffer import LatestFrameBuffer
from app.config.schema import AppConfig
from app.core.contracts import BoundingBox, Frame, PersonDetection
from app.core.interfaces import PersonDetector
from app.detection.buffer import LatestDetectionBuffer
from app.detection.worker import DetectionWorker
from app.tracking.buffer import LatestTrackingBuffer
from app.tracking.bytetrack import ByteTrackTracker
from app.tracking.worker import TrackerWorker


class StubDetector(PersonDetector):
    def __init__(self) -> None:
        self._seq = 0

    def initialize(self) -> None:
        pass

    def detect(self, frame: Frame) -> list[PersonDetection]:
        self._seq += 1
        return [
            PersonDetection(
                bbox=BoundingBox(
                    x1=100.0 + self._seq * 2.0,
                    y1=100.0,
                    x2=200.0 + self._seq * 2.0,
                    y2=300.0,
                ),
                confidence=0.92,
            )
        ]

    def shutdown(self) -> None:
        pass

    @property
    def model_name(self) -> str:
        return "stub_detector"


class TestTrackingEngineIntegration:
    def test_camera_to_detection_to_tracking_flow(self) -> None:
        frame_buf = LatestFrameBuffer()
        det_buf = LatestDetectionBuffer()
        trk_buf = LatestTrackingBuffer()

        detector = StubDetector()
        tracker = ByteTrackTracker()
        tracker.initialize()

        det_worker = DetectionWorker(
            detector=detector,
            detection_buffer=det_buf,
            metrics=None,  # type: ignore[arg-type]
            source_id="cam_0",
        )
        from app.detection.metrics import DetectionMetricsTracker
        det_worker._metrics = DetectionMetricsTracker()

        trk_worker = TrackerWorker(
            tracker=tracker,
            tracking_buffer=trk_buf,
            source_id="cam_0",
        )

        det_worker.start(frame_buffer=frame_buf)
        trk_worker.start(detection_buffer=det_buf, frame_buffer=frame_buf)

        try:
            # Push 3 frames
            for seq in range(1, 4):
                frame = Frame(
                    image=np.zeros((480, 640, 3), dtype=np.uint8),
                    timestamp=datetime.now(timezone.utc),
                    sequence_number=seq,
                    source_id="cam_0",
                )
                frame_buf.put(frame)

                # Wait for tracking output
                trk_res = trk_buf.get(timeout=1.0, wait_for_new=True)
                assert trk_res is not None
                assert len(trk_res.tracks) == 1

            # At frame 3, track ID should still be 1 (confirmed and stable)
            assert trk_res.tracks[0].track_id == 1
        finally:
            det_worker.stop(timeout=1.0)
            trk_worker.stop(timeout=1.0)
            tracker.shutdown()
