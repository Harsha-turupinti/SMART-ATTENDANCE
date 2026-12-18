"""Unit tests for TrackObservation, PersonTrack, and TrackingResult contracts."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.core.contracts import BoundingBox, PersonTrack, TrackingResult, TrackObservation
from app.core.types import ObservationType, PersonState, TrackId, TrackState


class TestPersonTrackContracts:
    @pytest.fixture
    def bbox(self) -> BoundingBox:
        return BoundingBox(x1=10.0, y1=20.0, x2=110.0, y2=220.0)

    @pytest.fixture
    def now_utc(self) -> datetime:
        return datetime.now(timezone.utc)

    def test_track_observation_creation(self, bbox: BoundingBox, now_utc: datetime) -> None:
        obs = TrackObservation(
            frame_id=1,
            timestamp=now_utc,
            bbox=bbox,
            confidence=0.88,
            observation_type=ObservationType.DETECTED,
        )
        assert obs.frame_id == 1
        assert obs.bbox == bbox
        assert obs.confidence == 0.88
        assert obs.observation_type == ObservationType.DETECTED

    def test_person_track_creation_and_properties(
        self, bbox: BoundingBox, now_utc: datetime
    ) -> None:
        track = PersonTrack(
            track_id=TrackId(1),
            source_id="cam_east",
            bbox=bbox,
            confidence=0.92,
            track_state=TrackState.CONFIRMED,
            observation_type=ObservationType.DETECTED,
            age=10,
            hits=8,
            consecutive_hits=4,
            consecutive_misses=0,
            time_since_update=0,
            state=PersonState.TRACKING,
            first_seen_timestamp=now_utc,
            last_seen_timestamp=now_utc,
            velocity=(1.5, -0.5),
        )

        assert track.track_id == 1
        assert track.source_id == "cam_east"
        assert track.is_confirmed is True
        assert track.is_lost is False
        assert 0.0 <= track.track_confidence <= 1.0
        assert track.velocity == (1.5, -0.5)

    def test_person_track_lost_state(self, bbox: BoundingBox) -> None:
        track = PersonTrack(
            track_id=TrackId(2),
            bbox=bbox,
            track_state=TrackState.LOST,
            observation_type=ObservationType.PREDICTED,
        )
        assert track.is_lost is True
        assert track.is_confirmed is False

    def test_to_legacy_track_conversion(self, bbox: BoundingBox) -> None:
        pt = PersonTrack(
            track_id=TrackId(3),
            bbox=bbox,
            confidence=0.85,
            age=5,
            hits=4,
            time_since_update=1,
            state=PersonState.TRACKING,
        )
        legacy = pt.to_legacy_track()
        assert legacy.track_id == 3
        assert legacy.bbox == bbox
        assert legacy.confidence == 0.85
        assert legacy.age == 5
        assert legacy.hits == 4
        assert legacy.time_since_update == 1
        assert legacy.state == PersonState.TRACKING

    def test_tracking_result_creation_and_counts(
        self, bbox: BoundingBox, now_utc: datetime
    ) -> None:
        t1 = PersonTrack(
            track_id=TrackId(1),
            bbox=bbox,
            track_state=TrackState.CONFIRMED,
        )
        t2 = PersonTrack(
            track_id=TrackId(2),
            bbox=bbox,
            track_state=TrackState.TENTATIVE,
        )
        t3 = PersonTrack(
            track_id=TrackId(3),
            bbox=bbox,
            track_state=TrackState.LOST,
        )

        result = TrackingResult(
            frame_id=42,
            timestamp=now_utc,
            source_id="cam_main",
            tracks=[t1, t2, t3],
            tracker_name="bytetrack",
            update_ms=3.5,
        )

        assert result.frame_id == 42
        assert result.source_id == "cam_main"
        assert result.tracker_name == "bytetrack"
        assert result.update_ms == 3.5
        assert result.active_count == 3
        assert result.confirmed_count == 1
        assert result.tentative_count == 1
        assert result.lost_count == 1
        assert len(result.confirmed_tracks) == 1
        assert result.confirmed_tracks[0].track_id == 1

    def test_frozen_immutability(self, bbox: BoundingBox) -> None:
        pt = PersonTrack(track_id=TrackId(1), bbox=bbox)
        with pytest.raises(ValidationError):
            pt.confidence = 0.5  # type: ignore[misc]
