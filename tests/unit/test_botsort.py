"""Unit tests for BoTSortTracker."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from app.config.schema import TrackingConfig
from app.core.contracts import BoundingBox, Frame, PersonDetection
from app.tracking.botsort import BoTSortTracker


class TestBoTSortTracker:
    @pytest.fixture
    def tracker(self) -> BoTSortTracker:
        config = TrackingConfig(provider="botsort", min_hits=2, max_lost_frames=5)
        t = BoTSortTracker(config=config)
        t.initialize()
        return t

    def make_frame(self, seq: int) -> Frame:
        return Frame(
            image=np.zeros((480, 640, 3), dtype=np.uint8),
            timestamp=datetime.now(timezone.utc),
            sequence_number=seq,
            source_id="test_cam",
        )

    def test_tracker_name(self, tracker: BoTSortTracker) -> None:
        assert tracker.tracker_name == "botsort"

    def test_tracking_flow(self, tracker: BoTSortTracker) -> None:
        f1 = self.make_frame(1)
        det1 = [PersonDetection(bbox=BoundingBox(x1=100, y1=100, x2=200, y2=300), confidence=0.9)]
        tracks1 = tracker.update(det1, f1)
        assert len(tracks1) == 1
        tid = tracks1[0].track_id

        f2 = self.make_frame(2)
        det2 = [PersonDetection(bbox=BoundingBox(x1=102, y1=102, x2=202, y2=302), confidence=0.88)]
        tracks2 = tracker.update(det2, f2)
        assert len(tracks2) == 1
        assert tracks2[0].track_id == tid

    def test_reset_clears_tracks(self, tracker: BoTSortTracker) -> None:
        f1 = self.make_frame(1)
        tracker.update([PersonDetection(bbox=BoundingBox(x1=100, y1=100, x2=200, y2=300), confidence=0.9)], f1)
        assert len(tracker.get_active_tracks()) == 1

        tracker.reset()
        assert len(tracker.get_active_tracks()) == 0
