"""Unit tests for Phase 3 tracking type definitions and enums."""

from __future__ import annotations

import pytest

from app.core.types import ObservationType, TrackId, TrackState


class TestTrackingTypes:
    def test_track_id_typing(self) -> None:
        tid = TrackId(42)
        assert isinstance(tid, int)
        assert tid == 42

    def test_track_state_enum_values(self) -> None:
        assert TrackState.TENTATIVE == "tentative"
        assert TrackState.CONFIRMED == "confirmed"
        assert TrackState.LOST == "lost"
        assert TrackState.REMOVED == "removed"

    def test_track_state_string_membership(self) -> None:
        states = [s.value for s in TrackState]
        assert "tentative" in states
        assert "confirmed" in states
        assert "lost" in states
        assert "removed" in states

    def test_observation_type_enum_values(self) -> None:
        assert ObservationType.DETECTED == "detected"
        assert ObservationType.PREDICTED == "predicted"

    def test_observation_type_str_behavior(self) -> None:
        assert str(ObservationType.DETECTED) == "detected"
        assert str(ObservationType.PREDICTED) == "predicted"
