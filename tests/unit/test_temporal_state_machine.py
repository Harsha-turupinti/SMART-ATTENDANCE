"""Unit tests for Phase 6 TemporalStateMachine."""

from datetime import datetime, timedelta, timezone
import pytest

from app.config.schema import TemporalLivenessConfig
from app.core.contracts import BoundingBox, TemporalObservationEntry
from app.core.types import PadDecision, TemporalLivenessState, TrackId, TrackStability
from app.temporal.state_machine import TemporalStateMachine


def _build_obs_window(
    count: int = 10,
    is_live: bool = True,
    is_usable: bool = True,
    current_pad_bona_fide: bool = False,
) -> list[TemporalObservationEntry]:
    t0 = datetime(2026, 9, 10, 10, 0, 0, tzinfo=timezone.utc)
    entries: list[TemporalObservationEntry] = []

    for i in range(count):
        if is_live:
            # Natural micro-motion
            cx = 100.0 + (i % 3) * 1.5
            cy = 100.0 + (i % 2) * 1.0
            yaw = (i % 3) * 1.0
            pitch = (i % 2) * 0.8
            score = 0.88
            dec = PadDecision.BONA_FIDE
        else:
            # Planar static spoof
            cx = 100.0
            cy = 100.0
            yaw = 0.0
            pitch = 0.0
            score = 0.20
            dec = PadDecision.PRESENTATION_ATTACK

        # Optional override for the last frame
        if i == count - 1 and current_pad_bona_fide:
            dec = PadDecision.BONA_FIDE
            score = 0.85

        bbox = BoundingBox(x1=cx - 25, y1=cy - 25, x2=cx + 25, y2=cy + 25)
        entries.append(
            TemporalObservationEntry(
                track_id=TrackId(1),
                frame_id=i,
                timestamp=t0 + timedelta(milliseconds=i * 100),
                face_bbox=bbox,
                detection_confidence=0.90,
                yaw=yaw,
                pitch=pitch,
                quality_score=0.8 if is_usable else 0.2,
                quality_usable=is_usable,
                passive_pad_score=score,
                passive_pad_decision=dec,
                frame_interval_ms=100.0,
            )
        )

    return entries


class TestTemporalStateMachine:
    def test_initial_state(self) -> None:
        config = TemporalLivenessConfig()
        sm = TemporalStateMachine(config)
        assert sm.state == TemporalLivenessState.PENDING
        assert sm.stability == TrackStability.NEW

    def test_transition_to_collecting(self) -> None:
        config = TemporalLivenessConfig(min_observations=8)
        sm = TemporalStateMachine(config)
        win = _build_obs_window(count=4, is_live=True)
        now = datetime.now(timezone.utc)

        state = sm.update(win, now)
        assert state == TemporalLivenessState.COLLECTING
        assert "Collecting temporal observations" in sm.reason

    def test_insufficient_quality_gate(self) -> None:
        config = TemporalLivenessConfig(min_observations=8)
        sm = TemporalStateMachine(config)
        win = _build_obs_window(count=10, is_usable=False)
        now = datetime.now(timezone.utc)

        state = sm.update(win, now)
        assert state == TemporalLivenessState.INSUFFICIENT_QUALITY
        assert "insufficient" in sm.reason.lower()

    def test_hysteresis_live_confirmation(self) -> None:
        config = TemporalLivenessConfig(min_observations=8, consecutive_live_required=3)
        sm = TemporalStateMachine(config)
        win = _build_obs_window(count=10, is_live=True)
        t0 = datetime(2026, 9, 10, 10, 0, 0, tzinfo=timezone.utc)

        # Eval 1: first qualifying window -> EVALUATING
        s1 = sm.update(win, t0)
        assert s1 == TemporalLivenessState.EVALUATING

        # Eval 2: second qualifying window -> EVALUATING
        s2 = sm.update(win, t0 + timedelta(milliseconds=100))
        assert s2 == TemporalLivenessState.EVALUATING

        # Eval 3: third qualifying window -> TEMPORAL_LIVE
        s3 = sm.update(win, t0 + timedelta(milliseconds=200))
        assert s3 == TemporalLivenessState.TEMPORAL_LIVE
        assert sm.stability == TrackStability.STABLE

    def test_spoof_detection(self) -> None:
        config = TemporalLivenessConfig(min_observations=8)
        sm = TemporalStateMachine(config)
        win = _build_obs_window(count=10, is_live=False)
        now = datetime.now(timezone.utc)

        state = sm.update(win, now)
        assert state == TemporalLivenessState.TEMPORAL_SPOOF

    def test_pad_conflict(self) -> None:
        config = TemporalLivenessConfig(min_observations=8)
        sm = TemporalStateMachine(config)
        # Consistent spoof over 9 frames, but the 10th frame reports BONA_FIDE
        win = _build_obs_window(count=10, is_live=False, current_pad_bona_fide=True)
        now = datetime.now(timezone.utc)

        state = sm.update(win, now)
        assert state == TemporalLivenessState.PAD_CONFLICT

    def test_mark_unstable(self) -> None:
        config = TemporalLivenessConfig(min_observations=8, consecutive_live_required=1)
        sm = TemporalStateMachine(config)
        win = _build_obs_window(count=10, is_live=True)
        t0 = datetime(2026, 9, 10, 10, 0, 0, tzinfo=timezone.utc)

        sm.update(win, t0)
        assert sm.state == TemporalLivenessState.TEMPORAL_LIVE

        sm.mark_unstable()
        assert sm.stability == TrackStability.UNSTABLE
        assert sm.state == TemporalLivenessState.TRACK_UNSTABLE

    def test_ttl_expiration(self) -> None:
        config = TemporalLivenessConfig(min_observations=8, result_ttl_seconds=2.0)
        sm = TemporalStateMachine(config)
        win = _build_obs_window(count=10, is_live=True)
        t0 = datetime(2026, 9, 10, 10, 0, 0, tzinfo=timezone.utc)

        sm.update(win, t0)
        # Fast forward 5 seconds (exceeds TTL) with few observations
        t_future = t0 + timedelta(seconds=5)
        small_win = _build_obs_window(count=3, is_live=True)
        state = sm.update(small_win, t_future)
        assert state == TemporalLivenessState.COLLECTING
        assert sm.stability == TrackStability.RECOVERING
