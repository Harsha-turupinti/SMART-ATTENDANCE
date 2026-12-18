"""Unit tests for TrackingMetricsTracker."""

from __future__ import annotations

import time
import pytest

from app.tracking.metrics import TrackingMetricsTracker


class TestTrackingMetricsTracker:
    def test_record_and_snapshot(self) -> None:
        metrics = TrackingMetricsTracker()
        metrics.start()

        metrics.record_update(
            update_ms=3.5,
            active_count=4,
            confirmed_count=3,
            tentative_count=1,
            lost_count=0,
            new_tracks_count=1,
        )

        snap = metrics.snapshot()
        assert snap.total_frames_tracked == 1
        assert snap.active_tracks == 4
        assert snap.confirmed_tracks == 3
        assert snap.total_tracks_created == 1
        assert snap.avg_update_ms == 3.5

    def test_reset(self) -> None:
        metrics = TrackingMetricsTracker()
        metrics.start()
        metrics.record_update(2.0, 1, 1, 0, 0)
        metrics.reset()

        snap = metrics.snapshot()
        assert snap.total_frames_tracked == 0
        assert snap.active_tracks == 0
