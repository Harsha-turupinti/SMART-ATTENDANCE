"""Unit tests for LatestFrameBuffer."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone

import numpy as np
import pytest

from app.camera.buffer import LatestFrameBuffer
from app.core.contracts import Frame


def _create_test_frame(seq: int, delay_s: float = 0.0) -> Frame:
    """Helper to generate a test frame with custom timestamp."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    ts = datetime.now(timezone.utc)
    if delay_s > 0:
        time.sleep(delay_s)
    return Frame(
        image=img,
        timestamp=ts,
        sequence_number=seq,
        source_id="test_buffer_cam",
        resolution=(100, 100),
    )


class TestLatestFrameBufferBasics:
    """Test fundamental buffer storage and retrieval properties."""

    def test_initial_state_empty(self) -> None:
        buf = LatestFrameBuffer(capacity=1)
        assert buf.is_empty is True
        assert buf.has_new_frame is False
        assert buf.total_put == 0
        assert buf.total_dropped == 0
        assert buf.total_consumed == 0
        assert buf.get_latest_nowait() is None

    def test_single_put_and_get(self) -> None:
        buf = LatestFrameBuffer(capacity=1)
        f1 = _create_test_frame(1)
        assert buf.put(f1) is True
        assert buf.is_empty is False
        assert buf.has_new_frame is True
        assert buf.total_put == 1
        assert buf.total_dropped == 0

        retrieved = buf.get_latest_nowait()
        assert retrieved is not None
        assert retrieved.sequence_number == 1
        assert buf.total_consumed == 1
        # Frame remains in buffer for non-blocking read, but has_new_frame is False
        assert buf.has_new_frame is False
        assert buf.is_empty is False

    def test_overwrites_stale_frames_and_increments_dropped(self) -> None:
        buf = LatestFrameBuffer(capacity=1)
        f1 = _create_test_frame(1)
        f2 = _create_test_frame(2)
        f3 = _create_test_frame(3)

        buf.put(f1)
        buf.put(f2)
        buf.put(f3)

        assert buf.total_put == 3
        assert buf.total_dropped == 2  # f1 and f2 were overwritten before consumption
        assert buf.peek().sequence_number == 3

        retrieved = buf.get_latest_nowait()
        assert retrieved is not None
        assert retrieved.sequence_number == 3
        assert buf.total_consumed == 1

    def test_get_timeout_on_empty_buffer(self) -> None:
        buf = LatestFrameBuffer(capacity=1)
        start = time.perf_counter()
        res = buf.get(timeout=0.05, wait_for_new=True)
        elapsed = time.perf_counter() - start
        assert res is None
        assert elapsed >= 0.04

    def test_frame_age_calculation(self) -> None:
        buf = LatestFrameBuffer(capacity=1)
        assert buf.get_frame_age_ms() == 0.0

        f1 = _create_test_frame(1)
        buf.put(f1)
        time.sleep(0.02)
        age = buf.get_frame_age_ms()
        assert age >= 15.0

    def test_clear_buffer(self) -> None:
        buf = LatestFrameBuffer(capacity=1)
        buf.put(_create_test_frame(1))
        assert buf.is_empty is False
        buf.clear()
        assert buf.is_empty is True
        assert buf.peek() is None


class TestLatestFrameBufferConcurrency:
    """Test thread-safety and synchronization primitives."""

    def test_producer_consumer_handshake(self) -> None:
        buf = LatestFrameBuffer(capacity=1)
        received: list[int] = []

        def consumer() -> None:
            for _ in range(5):
                frame = buf.get(timeout=1.0, wait_for_new=True)
                if frame is not None:
                    received.append(frame.sequence_number)

        t = threading.Thread(target=consumer, daemon=True)
        t.start()

        # Produce 5 frames with slight delay
        for i in range(1, 6):
            time.sleep(0.01)
            buf.put(_create_test_frame(i))

        t.join(timeout=2.0)
        assert len(received) >= 3
        # Ensure monotonically increasing
        assert received == sorted(received)

    def test_close_unblocks_waiting_consumer(self) -> None:
        buf = LatestFrameBuffer(capacity=1)
        consumer_returned = threading.Event()

        def consumer() -> None:
            res = buf.get(timeout=5.0, wait_for_new=True)
            if res is None:
                consumer_returned.set()

        t = threading.Thread(target=consumer, daemon=True)
        t.start()

        time.sleep(0.02)
        buf.close()
        t.join(timeout=1.0)
        assert consumer_returned.is_set()
        assert buf.is_closed is True
        # Further puts rejected
        assert buf.put(_create_test_frame(99)) is False
