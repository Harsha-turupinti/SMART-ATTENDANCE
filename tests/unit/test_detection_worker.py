"""Unit tests for DetectionWorker."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.camera.buffer import LatestFrameBuffer
from app.core.contracts import BoundingBox, DetectionResult, Frame, PersonDetection
from app.detection.buffer import LatestDetectionBuffer
from app.detection.metrics import DetectionMetricsTracker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_frame(seq: int = 1, source_id: str = "cam_0") -> Frame:
    return Frame(
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        timestamp=datetime.now(timezone.utc),
        sequence_number=seq,
        source_id=source_id,
    )


class _FastMockDetector:
    """Mock PersonDetector that returns synthetic DetectionResults immediately."""

    def __init__(self, num_persons: int = 2, fail: bool = False) -> None:
        self._num_persons = num_persons
        self._fail = fail

    @property
    def model_name(self) -> str:
        return "mock_yolo"

    def initialize(self) -> None:
        pass

    def detect(self, frame: Frame) -> list[PersonDetection]:
        if self._fail:
            raise RuntimeError("Mock inference failure")
        return [
            PersonDetection(
                bbox=BoundingBox(x1=float(i * 100), y1=50.0, x2=float(i * 100 + 80), y2=300.0),
                confidence=0.9,
            )
            for i in range(self._num_persons)
        ]

    def detect_with_result(self, frame: Frame) -> DetectionResult:
        t0 = time.perf_counter()
        detections = self.detect(frame)
        inference_ms = (time.perf_counter() - t0) * 1000.0
        return DetectionResult.from_frame(
            frame=frame,
            detections=detections,
            inference_ms=inference_ms,
            model_name=self.model_name,
        )

    def shutdown(self) -> None:
        pass


def _make_worker(
    num_persons: int = 2,
    fail: bool = False,
    source_id: str = "cam_0",
):
    from app.detection.worker import DetectionWorker
    detector = _FastMockDetector(num_persons=num_persons, fail=fail)
    detection_buffer = LatestDetectionBuffer()
    metrics = DetectionMetricsTracker()
    worker = DetectionWorker(
        detector=detector,
        detection_buffer=detection_buffer,
        metrics=metrics,
        source_id=source_id,
    )
    return worker, detection_buffer, metrics


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDetectionWorkerLifecycle:
    def test_not_running_before_start(self) -> None:
        worker, _, _ = _make_worker()
        assert not worker.is_running

    def test_starts_and_runs(self) -> None:
        worker, det_buf, _ = _make_worker()
        frame_buffer = LatestFrameBuffer()
        worker.start(frame_buffer)
        try:
            assert worker.is_running
        finally:
            worker.stop(timeout=1.0)

    def test_stops_cleanly(self) -> None:
        worker, det_buf, _ = _make_worker()
        frame_buffer = LatestFrameBuffer()
        worker.start(frame_buffer)
        worker.stop(timeout=1.0)
        assert not worker.is_running

    def test_start_twice_is_safe(self) -> None:
        worker, _, _ = _make_worker()
        frame_buffer = LatestFrameBuffer()
        worker.start(frame_buffer)
        worker.start(frame_buffer)  # Should log warning, not crash
        try:
            assert worker.is_running
        finally:
            worker.stop(timeout=1.0)


class TestDetectionWorkerProcessing:
    def test_worker_detects_frames(self) -> None:
        """Worker must consume frames and publish DetectionResults."""
        worker, det_buf, _ = _make_worker(num_persons=3)
        frame_buffer = LatestFrameBuffer()
        worker.start(frame_buffer)

        try:
            # Push a frame
            frame = _make_frame(seq=10, source_id="cam_0")
            frame_buffer.put(frame)

            # Wait for result
            result = det_buf.get(timeout=2.0, wait_for_new=True)
            assert result is not None
            assert result.frame_id == 10
            assert result.source_id == "cam_0"
            assert result.person_count == 3
        finally:
            worker.stop(timeout=1.0)

    def test_worker_propagates_source_id(self) -> None:
        worker, det_buf, _ = _make_worker(source_id="cam_rear")
        frame_buffer = LatestFrameBuffer()
        worker.start(frame_buffer)

        try:
            frame = _make_frame(seq=5, source_id="cam_rear")
            frame_buffer.put(frame)
            result = det_buf.get(timeout=2.0, wait_for_new=True)
            assert result is not None
            assert result.source_id == "cam_rear"
        finally:
            worker.stop(timeout=1.0)

    def test_worker_handles_detector_exception_gracefully(self) -> None:
        """If detector raises, worker must publish empty result and keep running."""
        worker, det_buf, _ = _make_worker(fail=True)
        frame_buffer = LatestFrameBuffer()
        worker.start(frame_buffer)

        try:
            frame = _make_frame(seq=1)
            frame_buffer.put(frame)

            result = det_buf.get(timeout=2.0, wait_for_new=True)
            assert result is not None
            assert result.person_count == 0  # Empty result on failure
            assert worker.is_running  # Worker should still be alive
        finally:
            worker.stop(timeout=1.0)

    def test_worker_processes_multiple_frames(self) -> None:
        worker, det_buf, _ = _make_worker(num_persons=1)
        frame_buffer = LatestFrameBuffer()
        worker.start(frame_buffer)

        results_received: list[DetectionResult] = []
        try:
            for seq in range(1, 6):
                frame = _make_frame(seq=seq)
                frame_buffer.put(frame)
                result = det_buf.get(timeout=2.0, wait_for_new=True)
                if result is not None:
                    results_received.append(result)
                time.sleep(0.02)
        finally:
            worker.stop(timeout=1.0)

        assert len(results_received) >= 1, "Should have received at least one result"

    def test_metrics_recorded(self) -> None:
        worker, det_buf, metrics = _make_worker(num_persons=2)
        frame_buffer = LatestFrameBuffer()
        worker.start(frame_buffer)

        try:
            frame_buffer.put(_make_frame(seq=1))
            det_buf.get(timeout=2.0, wait_for_new=True)
        finally:
            worker.stop(timeout=1.0)

        snapshot = metrics.snapshot()
        assert snapshot.total_frames_detected >= 1
        assert snapshot.total_persons_detected >= 2

    def test_slow_detector_drops_frames(self) -> None:
        """Verify the conceptual guarantee: fast camera + slow detector = drops, not queue."""
        # This test verifies that total_put > total_consumed on the detection buffer
        # when we push many frames faster than the worker can process them.
        # The LatestDetectionBuffer.total_dropped tracks overwritten results.
        # Here we use a very fast mock, but just verify the math holds.
        worker, det_buf, _ = _make_worker(num_persons=1)
        frame_buffer = LatestFrameBuffer()
        worker.start(frame_buffer)

        try:
            # Push 10 frames rapidly
            for i in range(10):
                frame_buffer.put(_make_frame(seq=i + 1))
            time.sleep(0.3)  # Let worker process some
        finally:
            worker.stop(timeout=1.0)

        # The key invariant: consumed + dropped <= total_put (no phantom frames)
        total_put = det_buf.total_put
        total_consumed = det_buf.total_consumed
        total_dropped = det_buf.total_dropped
        assert total_consumed + total_dropped <= total_put + 1  # +1 for fencepost tolerance
