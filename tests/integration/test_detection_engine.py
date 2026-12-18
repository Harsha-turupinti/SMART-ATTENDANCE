"""Integration tests for the Phase 2 detection engine.

Tests the full detection pipeline path:
  MockCamera → LatestFrameBuffer → DetectionWorker → LatestDetectionBuffer

No real YOLO model is used. A fast mock detector is injected.
Tests verify thread coordination, metadata propagation, and clean shutdown.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone

import numpy as np
import pytest

from app.camera.buffer import LatestFrameBuffer
from app.core.contracts import BoundingBox, DetectionResult, Frame, PersonDetection
from app.detection.buffer import LatestDetectionBuffer
from app.detection.metrics import DetectionMetricsTracker
from app.detection.worker import DetectionWorker


# ---------------------------------------------------------------------------
# Mock detector (no real inference)
# ---------------------------------------------------------------------------

class _MockDetector:
    """Fast, deterministic mock detector for integration tests."""

    def __init__(self, num_persons: int = 2, delay_ms: float = 0.0) -> None:
        self._num_persons = num_persons
        self._delay_ms = delay_ms

    @property
    def model_name(self) -> str:
        return "mock/integration"

    def initialize(self) -> None:
        pass

    def detect(self, frame: Frame) -> list[PersonDetection]:
        if self._delay_ms > 0:
            time.sleep(self._delay_ms / 1000.0)
        return [
            PersonDetection(
                bbox=BoundingBox(x1=float(i * 100), y1=50.0, x2=float(i * 100 + 80), y2=300.0),
                confidence=0.8 + i * 0.05,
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


def _make_frame(seq: int, source_id: str = "cam_front") -> Frame:
    return Frame(
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        timestamp=datetime.now(timezone.utc),
        sequence_number=seq,
        source_id=source_id,
    )


# ---------------------------------------------------------------------------
# Integration Tests
# ---------------------------------------------------------------------------

class TestDetectionEngineIntegration:

    def _build_pipeline(self, num_persons: int = 2, delay_ms: float = 0.0):
        detector = _MockDetector(num_persons=num_persons, delay_ms=delay_ms)
        frame_buffer = LatestFrameBuffer()
        detection_buffer = LatestDetectionBuffer()
        metrics = DetectionMetricsTracker()
        worker = DetectionWorker(
            detector=detector,
            detection_buffer=detection_buffer,
            metrics=metrics,
            source_id="cam_front",
        )
        return worker, frame_buffer, detection_buffer, metrics

    def test_detection_result_received(self) -> None:
        """A frame pushed to camera buffer must yield a DetectionResult."""
        worker, frame_buf, det_buf, _ = self._build_pipeline(num_persons=2)
        worker.start(frame_buf)

        try:
            frame_buf.put(_make_frame(seq=1))
            result = det_buf.get(timeout=3.0, wait_for_new=True)
            assert result is not None
            assert result.person_count == 2
        finally:
            worker.stop(timeout=1.0)

    def test_frame_metadata_propagated(self) -> None:
        """frame_id, timestamp, source_id must flow from Frame → DetectionResult."""
        worker, frame_buf, det_buf, _ = self._build_pipeline()
        worker.start(frame_buf)

        try:
            ts = datetime(2024, 9, 1, 8, 0, 0, tzinfo=timezone.utc)
            frame = Frame(
                image=np.zeros((480, 640, 3), dtype=np.uint8),
                timestamp=ts,
                sequence_number=77,
                source_id="cam_front",
            )
            frame_buf.put(frame)
            result = det_buf.get(timeout=3.0, wait_for_new=True)
            assert result is not None
            assert result.frame_id == 77
            assert result.timestamp == ts
            assert result.source_id == "cam_front"
        finally:
            worker.stop(timeout=1.0)

    def test_monotonic_frame_ids(self) -> None:
        """Detection results must come from monotonically increasing frames."""
        worker, frame_buf, det_buf, _ = self._build_pipeline()
        worker.start(frame_buf)
        collected: list[int] = []

        try:
            for seq in range(1, 11):
                frame_buf.put(_make_frame(seq=seq))
                result = det_buf.get(timeout=2.0, wait_for_new=True)
                if result is not None:
                    collected.append(result.frame_id)
                time.sleep(0.02)
        finally:
            worker.stop(timeout=1.0)

        assert len(collected) >= 1
        # IDs must be increasing (frames may be dropped but never out of order)
        for i in range(1, len(collected)):
            assert collected[i] >= collected[i - 1], (
                f"frame_id decreased: {collected[i-1]} → {collected[i]}"
            )

    def test_clean_shutdown_no_zombie_threads(self) -> None:
        """After stop(), the worker thread must not be alive."""
        worker, frame_buf, det_buf, _ = self._build_pipeline()
        worker.start(frame_buf)
        assert worker.is_running
        worker.stop(timeout=2.0)
        assert not worker.is_running

    def test_slow_detector_does_not_block_frame_producer(self) -> None:
        """Even with a slow detector, the frame producer must not stall."""
        # Detector takes 50ms per frame
        worker, frame_buf, det_buf, _ = self._build_pipeline(delay_ms=50.0)
        worker.start(frame_buf)

        push_times: list[float] = []
        try:
            t_start = time.perf_counter()
            for i in range(10):
                t0 = time.perf_counter()
                frame_buf.put(_make_frame(seq=i + 1))
                push_times.append(time.perf_counter() - t0)
            t_total = time.perf_counter() - t_start
        finally:
            worker.stop(timeout=1.0)

        # Pushing 10 frames must take << 50ms total (not 10 * 50ms = 500ms)
        # Each individual push must be nearly instant (<5ms)
        for pt in push_times:
            assert pt < 0.005, f"Frame push blocked for {pt*1000:.1f}ms — camera is being throttled!"

        # Total should be well under 100ms (10 instant puts)
        assert t_total < 0.1, f"10 frame pushes took {t_total*1000:.1f}ms — unexpected blocking!"

    def test_metrics_updated_after_detection(self) -> None:
        worker, frame_buf, det_buf, metrics = self._build_pipeline(num_persons=3)
        worker.start(frame_buf)

        try:
            frame_buf.put(_make_frame(seq=1))
            det_buf.get(timeout=3.0, wait_for_new=True)
        finally:
            worker.stop(timeout=1.0)

        snap = metrics.snapshot()
        assert snap.total_frames_detected >= 1
        assert snap.total_persons_detected >= 3
        assert snap.avg_persons_per_frame >= 1.0

    def test_empty_detection_result_on_no_persons(self) -> None:
        worker, frame_buf, det_buf, _ = self._build_pipeline(num_persons=0)
        worker.start(frame_buf)

        try:
            frame_buf.put(_make_frame(seq=1))
            result = det_buf.get(timeout=3.0, wait_for_new=True)
            assert result is not None
            assert result.person_count == 0
            assert result.detections == []
        finally:
            worker.stop(timeout=1.0)
