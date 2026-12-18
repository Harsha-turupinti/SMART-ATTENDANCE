"""Integration tests for classroom tracking scenarios.

Tests real-world requirements:
- ID persistence through continuous motion
- Occlusion tolerance and identity recovery
- Multiple persons maintaining independent IDs
- Person exit from frame (transition to LOST then REMOVED)
- Empty frame handling
- Multi-camera source_id scoping
- Session reset
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from app.config.schema import TrackingConfig
from app.core.contracts import BoundingBox, Frame, PersonDetection
from app.core.types import ObservationType, TrackState
from app.tracking.bytetrack import ByteTrackTracker


class TestTrackerClassroomScenarios:
    def make_frame(self, seq: int, source_id: str = "classroom_cam_1") -> Frame:
        return Frame(
            image=np.zeros((720, 1280, 3), dtype=np.uint8),
            timestamp=datetime.now(timezone.utc),
            sequence_number=seq,
            source_id=source_id,
        )

    def test_occlusion_and_recovery(self) -> None:
        """Student is tracked, briefly blocked by teacher/chair for 2 frames, then re-detected."""
        config = TrackingConfig(min_hits=2, max_lost_frames=5)
        tracker = ByteTrackTracker(config=config)
        tracker.initialize()

        # Frames 1-3: Student visible and sitting at desk
        for seq in range(1, 4):
            f = self.make_frame(seq)
            dets = [
                PersonDetection(
                    bbox=BoundingBox(x1=200, y1=200, x2=320, y2=500),
                    confidence=0.91,
                )
            ]
            res = tracker.update_with_result(dets, f)
            assert len(res.tracks) == 1
            orig_id = res.tracks[0].track_id
            if seq >= 2:
                assert res.tracks[0].track_state == TrackState.CONFIRMED

        # Frames 4-5: Temporary occlusion (no detection)
        for seq in range(4, 6):
            f = self.make_frame(seq)
            res = tracker.update_with_result([], f)
            # Track should still exist in LOST state (coasting)
            assert len(res.tracks) == 1
            assert res.tracks[0].track_id == orig_id
            assert res.tracks[0].track_state == TrackState.LOST
            assert res.tracks[0].observation_type == ObservationType.PREDICTED

        # Frame 6: Student reappears at desk
        f6 = self.make_frame(6)
        dets_reappear = [
            PersonDetection(
                bbox=BoundingBox(x1=202, y1=201, x2=322, y2=501),
                confidence=0.89,
            )
        ]
        res6 = tracker.update_with_result(dets_reappear, f6)
        assert len(res6.tracks) == 1
        # ID MUST be preserved!
        assert res6.tracks[0].track_id == orig_id
        assert res6.tracks[0].track_state == TrackState.CONFIRMED
        assert res6.tracks[0].observation_type == ObservationType.DETECTED

    def test_person_exits_frame_and_gets_purged(self) -> None:
        """Student leaves the room; track coasts, then gets removed after max_lost_frames."""
        config = TrackingConfig(min_hits=1, max_lost_frames=3)
        tracker = ByteTrackTracker(config=config)
        tracker.initialize()

        # Frame 1: Person present
        f1 = self.make_frame(1)
        res1 = tracker.update_with_result(
            [PersonDetection(bbox=BoundingBox(x1=100, y1=100, x2=200, y2=300), confidence=0.9)],
            f1,
        )
        assert len(res1.tracks) == 1
        assert res1.tracks[0].track_state == TrackState.CONFIRMED

        # Frames 2, 3, 4: Empty frames (miss 1, 2, 3) -> LOST
        for seq in range(2, 5):
            res = tracker.update_with_result([], self.make_frame(seq))
            assert len(res.tracks) == 1
            assert res.tracks[0].track_state == TrackState.LOST

        # Frame 5: Miss count exceeds max_lost_frames=3 -> track evicted!
        res5 = tracker.update_with_result([], self.make_frame(5))
        assert len(res5.tracks) == 0
        assert tracker.get_active_tracks() == []

    def test_multi_student_independent_identities(self) -> None:
        """Five students seated across classroom desks."""
        config = TrackingConfig(min_hits=2)
        tracker = ByteTrackTracker(config=config)
        tracker.initialize()

        # 5 desks at x = 100, 300, 500, 700, 900
        for seq in range(1, 4):
            dets = [
                PersonDetection(
                    bbox=BoundingBox(x1=100 + i * 200, y1=200, x2=220 + i * 200, y2=500),
                    confidence=0.90 + (i * 0.01),
                )
                for i in range(5)
            ]
            res = tracker.update_with_result(dets, self.make_frame(seq))
            assert len(res.tracks) == 5
            ids = [t.track_id for t in res.tracks]
            assert len(set(ids)) == 5  # All unique

    def test_source_id_scoping(self) -> None:
        """TrackingResult and PersonTrack propagate camera source_id accurately."""
        tracker = ByteTrackTracker()
        tracker.initialize()

        frame = self.make_frame(1, source_id="classroom_east_camera")
        res = tracker.update_with_result(
            [PersonDetection(bbox=BoundingBox(x1=50, y1=50, x2=150, y2=250), confidence=0.9)],
            frame,
        )
        assert res.source_id == "classroom_east_camera"
        assert res.tracks[0].source_id == "classroom_east_camera"

    def test_empty_frame_handling(self) -> None:
        """Tracker operates cleanly on an empty frame without errors."""
        tracker = ByteTrackTracker()
        tracker.initialize()

        frame = self.make_frame(1)
        res = tracker.update_with_result([], frame)
        assert res.active_count == 0
        assert res.tracks == []
