"""Unit tests for TrackerWorker background thread."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import pytest

from app.core.contracts import BoundingBox, DetectionResult, PersonDetection
from app.detection.buffer import LatestDetectionBuffer
from app.tracking.buffer import LatestTrackingBuffer
from app.tracking.bytetrack import ByteTrackTracker
from app.tracking.worker import TrackerWorker


class TestTrackerWorker:
    def test_worker_lifecycle_and_pipeline(self) -> None:
        tracker = ByteTrackTracker()
        tracker.initialize()
        det_buffer = LatestDetectionBuffer()
        trk_buffer = LatestTrackingBuffer()

        worker = TrackerWorker(
            tracker=tracker,
            tracking_buffer=trk_buffer,
            source_id="test_cam",
        )

        assert worker.is_running is False
        worker.start(detection_buffer=det_buffer)
        assert worker.is_running is True

        # Send a detection
        det_result = DetectionResult(
            frame_id=1,
            timestamp=datetime.now(timezone.utc),
            source_id="test_cam",
            detections=[
                PersonDetection(
                    bbox=BoundingBox(x1=50, y1=50, x2=150, y2=250),
                    confidence=0.95,
                )
            ],
        )
        det_buffer.put(det_result)

        # Wait for tracking worker to produce result
        trk_result = trk_buffer.get(timeout=1.0, wait_for_new=True)
        assert trk_result is not None
        assert trk_result.frame_id == 1
        assert trk_result.source_id == "test_cam"
        assert len(trk_result.tracks) == 1

        worker.stop(timeout=1.0)
        assert worker.is_running is False
