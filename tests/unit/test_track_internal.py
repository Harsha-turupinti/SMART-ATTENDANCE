"""Unit tests for TrackInternal lifecycle and state transitions."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.core.contracts import BoundingBox, PersonDetection
from app.core.types import ObservationType, TrackId, TrackState
from app.tracking.track import TrackInternal


class TestTrackInternal:
    @pytest.fixture
    def detection(self) -> PersonDetection:
        return PersonDetection(
            bbox=BoundingBox(x1=50.0, y1=50.0, x2=150.0, y2=250.0),
            confidence=0.90,
            class_id=0,
        )

    @pytest.fixture
    def now_utc(self) -> datetime:
        return datetime.now(timezone.utc)

    def test_initialization_state(
        self, detection: PersonDetection, now_utc: datetime
    ) -> None:
        track = TrackInternal(
            track_id=TrackId(1),
            source_id="cam_0",
            detection=detection,
            frame_id=10,
            timestamp=now_utc,
            min_hits=3,
        )

        assert track.track_id == 1
        assert track.source_id == "cam_0"
        assert track.track_state == TrackState.TENTATIVE
        assert track.hits == 1
        assert track.consecutive_hits == 1
        assert track.consecutive_misses == 0
        assert track.age == 1
        assert track.observation_type == ObservationType.DETECTED
        assert len(track.history) == 1

    def test_transition_tentative_to_confirmed(
        self, detection: PersonDetection, now_utc: datetime
    ) -> None:
        track = TrackInternal(
            track_id=TrackId(1),
            source_id="cam_0",
            detection=detection,
            frame_id=1,
            timestamp=now_utc,
            min_hits=3,
        )
        assert track.track_state == TrackState.TENTATIVE

        # Hit 2
        track.predict()
        track.update(detection, frame_id=2, timestamp=now_utc)
        assert track.track_state == TrackState.TENTATIVE

        # Hit 3 -> CONFIRMED
        track.predict()
        track.update(detection, frame_id=3, timestamp=now_utc)
        assert track.track_state == TrackState.CONFIRMED

    def test_tentative_miss_causes_immediate_removal(
        self, detection: PersonDetection, now_utc: datetime
    ) -> None:
        track = TrackInternal(
            track_id=TrackId(1),
            source_id="cam_0",
            detection=detection,
            frame_id=1,
            timestamp=now_utc,
            min_hits=3,
        )
        assert track.track_state == TrackState.TENTATIVE

        track.predict()
        track.mark_missed(frame_id=2, timestamp=now_utc)
        assert track.track_state == TrackState.REMOVED
        assert track.is_active is False

    def test_confirmed_miss_becomes_lost(
        self, detection: PersonDetection, now_utc: datetime
    ) -> None:
        track = TrackInternal(
            track_id=TrackId(1),
            source_id="cam_0",
            detection=detection,
            frame_id=1,
            timestamp=now_utc,
            min_hits=1,  # immediate confirmation
        )
        assert track.track_state == TrackState.CONFIRMED

        track.predict()
        track.mark_missed(frame_id=2, timestamp=now_utc)
        assert track.track_state == TrackState.LOST
        assert track.is_active is True

    def test_lost_recovery(
        self, detection: PersonDetection, now_utc: datetime
    ) -> None:
        track = TrackInternal(
            track_id=TrackId(1),
            source_id="cam_0",
            detection=detection,
            frame_id=1,
            timestamp=now_utc,
            min_hits=1,
        )
        track.predict()
        track.mark_missed(frame_id=2, timestamp=now_utc)
        assert track.track_state == TrackState.LOST

        # Recover on frame 3
        track.predict()
        track.update(detection, frame_id=3, timestamp=now_utc)
        assert track.track_state == TrackState.CONFIRMED

    def test_lost_expires_after_max_lost_frames(
        self, detection: PersonDetection, now_utc: datetime
    ) -> None:
        track = TrackInternal(
            track_id=TrackId(1),
            source_id="cam_0",
            detection=detection,
            frame_id=1,
            timestamp=now_utc,
            min_hits=1,
            max_lost_frames=3,
        )

        for fid in range(2, 5):  # 3 misses
            track.predict()
            track.mark_missed(frame_id=fid, timestamp=now_utc)
            assert track.track_state == TrackState.LOST

        # 4th miss exceeds max_lost_frames=3
        track.predict()
        track.mark_missed(frame_id=5, timestamp=now_utc)
        assert track.track_state == TrackState.REMOVED
        assert track.is_active is False

    def test_bounded_history(
        self, detection: PersonDetection, now_utc: datetime
    ) -> None:
        track = TrackInternal(
            track_id=TrackId(1),
            source_id="cam_0",
            detection=detection,
            frame_id=1,
            timestamp=now_utc,
            history_size=5,
        )
        for i in range(2, 12):
            track.predict()
            track.update(detection, frame_id=i, timestamp=now_utc)

        assert len(track.history) == 5
        assert track.history[-1].frame_id == 11
