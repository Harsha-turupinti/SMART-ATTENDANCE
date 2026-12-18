"""Unit tests for ByteTrackTracker."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from app.config.schema import TrackingConfig
from app.core.contracts import BoundingBox, Frame, PersonDetection
from app.core.types import ObservationType, TrackState
from app.tracking.bytetrack import ByteTrackTracker


class TestByteTrackTracker:
    @pytest.fixture
    def tracker(self) -> ByteTrackTracker:
        config = TrackingConfig(
            min_hits=2,
            max_lost_frames=5,
            high_thresh=0.5,
            low_thresh=0.1,
            new_track_thresh=0.6,
        )
        t = ByteTrackTracker(config=config)
        t.initialize()
        return t

    def make_frame(self, seq: int) -> Frame:
        return Frame(
            image=np.zeros((480, 640, 3), dtype=np.uint8),
            timestamp=datetime.now(timezone.utc),
            sequence_number=seq,
            source_id="test_cam",
        )

    def test_single_person_tracks_consistently(self, tracker: ByteTrackTracker) -> None:
        frame1 = self.make_frame(1)
        det1 = [
            PersonDetection(
                bbox=BoundingBox(x1=100, y1=100, x2=200, y2=300),
                confidence=0.9,
            )
        ]
        tracks1 = tracker.update(det1, frame1)
        assert len(tracks1) == 1
        track_id = tracks1[0].track_id
        assert tracks1[0].track_state == TrackState.TENTATIVE

        # Second frame: slightly shifted box
        frame2 = self.make_frame(2)
        det2 = [
            PersonDetection(
                bbox=BoundingBox(x1=102, y1=101, x2=202, y2=301),
                confidence=0.88,
            )
        ]
        tracks2 = tracker.update(det2, frame2)
        assert len(tracks2) == 1
        assert tracks2[0].track_id == track_id  # ID maintained!
        assert tracks2[0].track_state == TrackState.CONFIRMED  # min_hits=2 met

    def test_two_stage_low_confidence_association(self, tracker: ByteTrackTracker) -> None:
        # Frame 1: High confidence detection -> creates track
        f1 = self.make_frame(1)
        tracks1 = tracker.update(
            [PersonDetection(bbox=BoundingBox(x1=50, y1=50, x2=150, y2=250), confidence=0.9)],
            f1,
        )
        tid = tracks1[0].track_id

        # Frame 2: High confidence detection -> confirms track
        f2 = self.make_frame(2)
        tracker.update(
            [PersonDetection(bbox=BoundingBox(x1=51, y1=50, x2=151, y2=250), confidence=0.85)],
            f2,
        )

        # Frame 3: Person partially occluded, confidence drops to 0.3 (below high_thresh 0.5, above low_thresh 0.1)
        f3 = self.make_frame(3)
        tracks3 = tracker.update(
            [PersonDetection(bbox=BoundingBox(x1=52, y1=51, x2=152, y2=251), confidence=0.3)],
            f3,
        )
        assert len(tracks3) == 1
        assert tracks3[0].track_id == tid  # Track recovered via low-confidence pool!
        assert tracks3[0].observation_type == ObservationType.DETECTED

    def test_unmatched_low_confidence_never_spawns_new_track(self, tracker: ByteTrackTracker) -> None:
        f1 = self.make_frame(1)
        # Only low confidence detection on empty scene
        tracks = tracker.update(
            [PersonDetection(bbox=BoundingBox(x1=50, y1=50, x2=150, y2=250), confidence=0.3)],
            f1,
        )
        # Should NOT spawn a new track because confidence < new_track_thresh
        assert len(tracks) == 0

    def test_multi_person_unique_ids(self, tracker: ByteTrackTracker) -> None:
        f1 = self.make_frame(1)
        dets = [
            PersonDetection(bbox=BoundingBox(x1=50, y1=50, x2=150, y2=250), confidence=0.9),
            PersonDetection(bbox=BoundingBox(x1=300, y1=50, x2=400, y2=250), confidence=0.92),
            PersonDetection(bbox=BoundingBox(x1=500, y1=50, x2=600, y2=250), confidence=0.88),
        ]
        tracks = tracker.update(dets, f1)
        assert len(tracks) == 3
        ids = {t.track_id for t in tracks}
        assert len(ids) == 3

    def test_reset_and_shutdown(self, tracker: ByteTrackTracker) -> None:
        f1 = self.make_frame(1)
        tracker.update(
            [PersonDetection(bbox=BoundingBox(x1=50, y1=50, x2=150, y2=250), confidence=0.9)],
            f1,
        )
        assert len(tracker.get_active_tracks()) == 1

        tracker.reset()
        assert len(tracker.get_active_tracks()) == 0

        tracker.shutdown()
        assert tracker.is_initialized is False
