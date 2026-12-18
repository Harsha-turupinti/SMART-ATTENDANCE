"""Unit tests for LatestDetectionBuffer."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone

import pytest

from app.core.contracts import BoundingBox, DetectionResult, PersonDetection


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_result(frame_id: int = 1, person_count: int = 0) -> DetectionResult:
    detections = [
        PersonDetection(
            bbox=BoundingBox(x1=0.0, y1=0.0, x2=100.0, y2=200.0),
            confidence=0.9,
        )
        for _ in range(person_count)
    ]
    return DetectionResult(
        frame_id=frame_id,
        timestamp=datetime.now(timezone.utc),
        source_id="cam_0",
        detections=detections,
        inference_ms=10.0,
        frame_width=640,
        frame_height=480,
        model_name="yolo/yolov8n.pt",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestLatestDetectionBuffer:
    def test_import(self) -> None:
        from app.detection.buffer import LatestDetectionBuffer
        buf = LatestDetectionBuffer()
        assert buf is not None

    def test_starts_empty(self) -> None:
        from app.detection.buffer import LatestDetectionBuffer
        buf = LatestDetectionBuffer()
        assert buf.is_empty
        assert not buf.has_new_result

    def test_put_and_get_nowait(self) -> None:
        from app.detection.buffer import LatestDetectionBuffer
        buf = LatestDetectionBuffer()
        result = _make_result(frame_id=7, person_count=2)
        assert buf.put(result) is True
        retrieved = buf.get_latest_nowait()
        assert retrieved is not None
        assert retrieved.frame_id == 7
        assert retrieved.person_count == 2

    def test_single_slot_overwrite(self) -> None:
        """Only the latest result survives — first is overwritten."""
        from app.detection.buffer import LatestDetectionBuffer
        buf = LatestDetectionBuffer()
        buf.put(_make_result(frame_id=1))
        buf.put(_make_result(frame_id=2))
        buf.put(_make_result(frame_id=3))

        result = buf.get_latest_nowait()
        assert result is not None
        assert result.frame_id == 3

    def test_overwrite_increments_dropped(self) -> None:
        from app.detection.buffer import LatestDetectionBuffer
        buf = LatestDetectionBuffer()
        buf.put(_make_result(1))
        buf.put(_make_result(2))  # first overwritten
        buf.put(_make_result(3))  # second overwritten
        assert buf.total_dropped == 2

    def test_total_put_and_consumed(self) -> None:
        from app.detection.buffer import LatestDetectionBuffer
        buf = LatestDetectionBuffer()
        buf.put(_make_result(1))
        buf.put(_make_result(2))
        buf.get_latest_nowait()
        assert buf.total_put == 2
        assert buf.total_consumed == 1

    def test_get_nowait_returns_none_when_empty(self) -> None:
        from app.detection.buffer import LatestDetectionBuffer
        buf = LatestDetectionBuffer()
        assert buf.get_latest_nowait() is None

    def test_capacity_is_one(self) -> None:
        from app.detection.buffer import LatestDetectionBuffer
        buf = LatestDetectionBuffer()
        assert buf.capacity == 1

    def test_closed_buffer_returns_none(self) -> None:
        from app.detection.buffer import LatestDetectionBuffer
        buf = LatestDetectionBuffer()
        buf.put(_make_result(1))
        buf.close()
        assert buf.is_closed
        assert buf.get_latest_nowait() is None

    def test_put_on_closed_returns_false(self) -> None:
        from app.detection.buffer import LatestDetectionBuffer
        buf = LatestDetectionBuffer()
        buf.close()
        assert buf.put(_make_result(1)) is False

    def test_clear(self) -> None:
        from app.detection.buffer import LatestDetectionBuffer
        buf = LatestDetectionBuffer()
        buf.put(_make_result(1))
        assert not buf.is_empty
        buf.clear()
        assert buf.is_empty

    def test_peek_does_not_consume(self) -> None:
        from app.detection.buffer import LatestDetectionBuffer
        buf = LatestDetectionBuffer()
        result = _make_result(5)
        buf.put(result)
        peeked = buf.peek()
        assert peeked is not None
        assert peeked.frame_id == 5
        # has_new_result should still be True (not consumed)
        assert buf.has_new_result

    def test_close_wakes_blocking_consumer(self) -> None:
        """close() must wake up any thread blocked in get()."""
        from app.detection.buffer import LatestDetectionBuffer
        buf = LatestDetectionBuffer()
        results: list = []

        def _consumer():
            # Block waiting for new result
            r = buf.get(timeout=5.0, wait_for_new=True)
            results.append(r)

        t = threading.Thread(target=_consumer, daemon=True)
        t.start()
        time.sleep(0.05)
        buf.close()
        t.join(timeout=1.0)
        assert not t.is_alive(), "Consumer thread should have exited after close()"
        assert results == [None]

    def test_thread_safe_concurrent_puts(self) -> None:
        """Multiple writers must not corrupt the buffer."""
        from app.detection.buffer import LatestDetectionBuffer
        buf = LatestDetectionBuffer()
        errors: list[Exception] = []

        def _writer(fid: int) -> None:
            try:
                for i in range(50):
                    buf.put(_make_result(fid * 100 + i))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_writer, args=(i,), daemon=True) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=2.0)

        assert not errors, f"Concurrent write errors: {errors}"
        result = buf.get_latest_nowait()
        assert result is not None  # something made it in
