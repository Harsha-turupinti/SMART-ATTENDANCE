"""Unit tests for Phase 6 TemporalLivenessProvider."""

from datetime import datetime, timedelta, timezone
import numpy as np
import pytest

from app.config.schema import TemporalLivenessConfig
from app.core.contracts import (
    BoundingBox,
    FaceDetection,
    FaceQuality,
    Frame,
    LivenessResult,
    TemporalLivenessObservation,
)
from app.core.types import (
    FaceQualityLevel,
    LivenessState,
    PadDecision,
    TemporalLivenessState,
    TrackId,
    TrackStability,
)
from app.temporal.provider import TemporalLivenessProvider


def _dummy_frame(sequence_number: int = 0, timestamp: datetime = None) -> Frame:
    ts = timestamp or datetime.now(timezone.utc)
    return Frame(
        image=np.zeros((200, 200, 3), dtype=np.uint8),
        timestamp=ts,
        sequence_number=sequence_number,
        source_id="cam_0",
    )


def _dummy_face(
    track_id: int = 1,
    cx: float = 100.0,
    cy: float = 100.0,
) -> FaceDetection:
    return FaceDetection(
        bbox=BoundingBox(x1=cx - 20, y1=cy - 20, x2=cx + 20, y2=cy + 20),
        confidence=0.95,
        track_id=TrackId(track_id),
    )


def _dummy_quality(usable: bool = True, yaw: float = 0.0, pitch: float = 0.0) -> FaceQuality:
    return FaceQuality(
        score=0.85 if usable else 0.20,
        level=FaceQualityLevel.GOOD if usable else FaceQualityLevel.UNUSABLE,
        is_usable=usable,
        sharpness=0.80 if usable else 0.15,
        brightness=0.50,
        yaw=yaw,
        pitch=pitch,
    )


def _dummy_liveness_result(
    track_id: int = 1,
    is_live: bool = True,
    score: float = 0.88,
) -> LivenessResult:
    return LivenessResult(
        score=score,
        confidence=0.90,
        state=LivenessState.LIVE if is_live else LivenessState.SPOOF,
        decision=PadDecision.BONA_FIDE if is_live else PadDecision.PRESENTATION_ATTACK,
        track_id=TrackId(track_id),
    )


class TestTemporalLivenessProvider:
    def test_lifecycle(self) -> None:
        config = TemporalLivenessConfig()
        provider = TemporalLivenessProvider(config=config, source_id="test_cam")
        assert not provider.is_initialized

        provider.initialize()
        assert provider.is_initialized

        provider.shutdown()
        assert not provider.is_initialized

    def test_observe_and_evaluate_insufficient_history(self) -> None:
        config = TemporalLivenessConfig(min_observations=8)
        provider = TemporalLivenessProvider(config=config)
        provider.initialize()

        t0 = datetime(2026, 9, 10, 10, 0, 0, tzinfo=timezone.utc)
        # Feed 3 observations
        for i in range(3):
            f = _dummy_frame(i, t0 + timedelta(milliseconds=i * 100))
            face = _dummy_face(1, cx=100.0 + i, cy=100.0 + i)
            provider.observe(
                track_id=TrackId(1),
                face=face,
                frame=f,
                quality=_dummy_quality(True),
                passive_pad_result=_dummy_liveness_result(1, True, 0.9),
            )

        obs = provider.evaluate(TrackId(1), frame_id=2, timestamp=t0 + timedelta(milliseconds=200))
        assert isinstance(obs, TemporalLivenessObservation)
        assert obs.state == TemporalLivenessState.COLLECTING
        assert obs.observation_count == 3
        assert obs.track_stability == TrackStability.NEW

    def test_evaluate_reaches_temporal_live(self) -> None:
        config = TemporalLivenessConfig(
            min_observations=5,
            consecutive_live_required=2,
            sampling_interval_ms=50.0,
        )
        provider = TemporalLivenessProvider(config=config)
        provider.initialize()

        t0 = datetime(2026, 9, 10, 10, 0, 0, tzinfo=timezone.utc)
        # Feed 8 natural live observations
        for i in range(8):
            f = _dummy_frame(i, t0 + timedelta(milliseconds=i * 100))
            face = _dummy_face(1, cx=100.0 + (i % 3) * 2.0, cy=100.0 + (i % 2) * 1.5)
            provider.observe(
                track_id=TrackId(1),
                face=face,
                frame=f,
                quality=_dummy_quality(True, yaw=(i % 3) * 1.2),
                passive_pad_result=_dummy_liveness_result(1, True, 0.88),
            )
            # Evaluate after step 6 and step 7
            if i >= 6:
                obs = provider.evaluate(TrackId(1), frame_id=i, timestamp=f.timestamp)

        assert obs.state == TemporalLivenessState.TEMPORAL_LIVE
        assert obs.temporal_live_score >= config.live_score_threshold
        assert obs.track_stability == TrackStability.STABLE
        assert obs.observation_count >= 5

    def test_rate_limiting_cache(self) -> None:
        config = TemporalLivenessConfig(sampling_interval_ms=200.0)
        provider = TemporalLivenessProvider(config=config)
        provider.initialize()

        t0 = datetime(2026, 9, 10, 10, 0, 0, tzinfo=timezone.utc)
        f = _dummy_frame(0, t0)
        face = _dummy_face(1)
        provider.observe(TrackId(1), face, f, _dummy_quality(True))

        obs1 = provider.evaluate(TrackId(1), frame_id=0, timestamp=t0)
        # Immediate subsequent call at +10ms (well below 200ms)
        obs2 = provider.evaluate(TrackId(1), frame_id=1, timestamp=t0 + timedelta(milliseconds=10))

        assert obs2.state == obs1.state
        assert obs2.frame_id == 1

    def test_multi_track_isolation(self) -> None:
        config = TemporalLivenessConfig(min_observations=5, sampling_interval_ms=10.0)
        provider = TemporalLivenessProvider(config=config)
        provider.initialize()

        t0 = datetime(2026, 9, 10, 10, 0, 0, tzinfo=timezone.utc)
        for i in range(8):
            ts = t0 + timedelta(milliseconds=i * 100)
            f = _dummy_frame(i, ts)

            # Track 1: Real live
            provider.observe(
                TrackId(1),
                _dummy_face(1, cx=50.0 + i, cy=50.0),
                f,
                _dummy_quality(True),
                _dummy_liveness_result(1, True, 0.90),
            )

            # Track 2: Spoof (static, low pad score)
            provider.observe(
                TrackId(2),
                _dummy_face(2, cx=150.0, cy=150.0),
                f,
                _dummy_quality(True),
                _dummy_liveness_result(2, False, 0.15),
            )

        obs_t1 = provider.evaluate(TrackId(1), frame_id=7, timestamp=ts)
        obs_t2 = provider.evaluate(TrackId(2), frame_id=7, timestamp=ts)

        assert obs_t1.track_id == TrackId(1)
        assert obs_t2.track_id == TrackId(2)
        assert obs_t1.temporal_live_score > obs_t2.temporal_live_score
        assert obs_t2.state == TemporalLivenessState.TEMPORAL_SPOOF

    def test_expire_track(self) -> None:
        provider = TemporalLivenessProvider(config=TemporalLivenessConfig())
        provider.initialize()

        f = _dummy_frame(0)
        provider.observe(TrackId(1), _dummy_face(1), f)
        provider.observe(TrackId(2), _dummy_face(2), f)

        provider.expire_track(TrackId(1))
        # Evaluating expired track should start as PENDING with 0 observations
        obs = provider.evaluate(TrackId(1), frame_id=1)
        assert obs.state == TemporalLivenessState.PENDING
        assert obs.observation_count == 0
