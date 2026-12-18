"""Unit tests for TrackingConfig schema and validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config.schema import TrackingConfig


class TestTrackingConfig:
    def test_default_values(self) -> None:
        cfg = TrackingConfig()
        assert cfg.provider == "bytetrack"
        assert cfg.high_thresh == 0.5
        assert cfg.low_thresh == 0.1
        assert cfg.new_track_thresh == 0.6
        assert cfg.iou_threshold == 0.3
        assert cfg.second_iou_threshold == 0.5
        assert cfg.min_hits == 3
        assert cfg.max_lost_frames == 30
        assert cfg.max_age == 30
        assert cfg.max_tracks == 200
        assert cfg.history_size == 30
        assert cfg.gmc_enabled is False
        assert cfg.reid_enabled is False

    def test_custom_values(self) -> None:
        cfg = TrackingConfig(
            provider="botsort",
            high_thresh=0.7,
            low_thresh=0.2,
            new_track_thresh=0.8,
            iou_threshold=0.4,
            second_iou_threshold=0.6,
            min_hits=5,
            max_lost_frames=45,
            max_tracks=500,
            history_size=50,
            gmc_enabled=True,
            reid_enabled=True,
        )
        assert cfg.provider == "botsort"
        assert cfg.high_thresh == 0.7
        assert cfg.min_hits == 5
        assert cfg.max_lost_frames == 45
        assert cfg.max_age == 45
        assert cfg.gmc_enabled is True
        assert cfg.reid_enabled is True

    def test_max_age_and_max_lost_frames_sync(self) -> None:
        cfg1 = TrackingConfig(max_age=50)
        assert cfg1.max_lost_frames == 50
        assert cfg1.max_age == 50

        cfg2 = TrackingConfig(max_lost_frames=60)
        assert cfg2.max_lost_frames == 60
        assert cfg2.max_age == 60

    def test_threshold_ranges_validation(self) -> None:
        with pytest.raises(ValidationError):
            TrackingConfig(high_thresh=1.5)

        with pytest.raises(ValidationError):
            TrackingConfig(low_thresh=-0.1)

        with pytest.raises(ValidationError):
            TrackingConfig(min_hits=0)

        with pytest.raises(ValidationError):
            TrackingConfig(max_lost_frames=0)

    def test_extra_fields_forbidden(self) -> None:
        with pytest.raises(ValidationError):
            TrackingConfig(non_existent_key=123)  # type: ignore[call-arg]
