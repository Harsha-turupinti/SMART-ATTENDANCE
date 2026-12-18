"""Unit tests for LatestTrackingBuffer."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone

import pytest

from app.core.contracts import BoundingBox, PersonTrack, TrackingResult
from app.core.types import TrackId
from app.tracking.buffer import LatestTrackingBuffer


class TestLatestTrackingBuffer:
    def make_result(self, seq: int) -> TrackingResult:
        return TrackingResult(
            frame_id=seq,
            timestamp=datetime.now(timezone.utc),
            source_id="cam_0",
            tracks=[
                PersonTrack(
                    track_id=TrackId(1),
                    bbox=BoundingBox(x1=10, y1=10, x2=20, y2=20),
                )
            ],
            tracker_name="bytetrack",
        )

    def test_initially_empty(self) -> None:
        buf = LatestTrackingBuffer()
        assert buf.is_empty is True
        assert buf.capacity == 1
        assert buf.total_put == 0
        assert buf.total_consumed == 0
        assert buf.total_dropped == 0

    def test_put_and_get(self) -> None:
        buf = LatestTrackingBuffer()
        res = self.make_result(1)
        assert buf.put(res) is True
        assert buf.is_empty is False

        got = buf.get(timeout=0.1)
        assert got is not None
        assert got.frame_id == 1
        assert buf.total_consumed == 1

    def test_overwrite_counts_as_dropped(self) -> None:
        buf = LatestTrackingBuffer()
        buf.put(self.make_result(1))
        buf.put(self.make_result(2))

        assert buf.total_put == 2
        assert buf.total_dropped == 1

        got = buf.get(timeout=0.1)
        assert got is not None
        assert got.frame_id == 2

    def test_close_wakes_waiters(self) -> None:
        buf = LatestTrackingBuffer()

        def closer() -> None:
            time.sleep(0.05)
            buf.close()

        threading.Thread(target=closer, daemon=True).start()
        got = buf.get(timeout=1.0, wait_for_new=True)
        assert got is None
        assert buf.is_closed is True
