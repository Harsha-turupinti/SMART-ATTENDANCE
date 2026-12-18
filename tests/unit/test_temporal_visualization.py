"""Unit tests for Phase 6 temporal visualization and security status fusion."""

from datetime import datetime, timezone
import numpy as np
import pytest

from app.core.contracts import (
    BoundingBox,
    FaceDetection,
    FaceQuality,
    LivenessResult,
    TemporalLivenessObservation,
    Track,
)
from app.core.types import (
    DetectionSecurityState,
    FaceQualityLevel,
    LivenessState,
    PadDecision,
    TemporalLivenessState,
    TrackId,
)
from app.liveness.visualization import LivenessVisualizer, PadVisualStatus


def _make_temporal_obs(
    track_id: int = 1,
    state: TemporalLivenessState = TemporalLivenessState.TEMPORAL_LIVE,
    score: float = 0.85,
) -> TemporalLivenessObservation:
    now = datetime.now(timezone.utc)
    return TemporalLivenessObservation(
        track_id=TrackId(track_id),
        frame_id=0,
        timestamp=now,
        state=state,
        temporal_live_score=score,
        temporal_spoof_score=1.0 - score,
        window_duration_s=3.0,
        observation_count=15,
        effective_fps=10.0,
        bbox_motion_mean_px=3.2,
        pose_variation_yaw=1.8,
        pose_variation_pitch=1.2,
        passive_pad_score_mean=score,
        passive_pad_consistent_live=(state == TemporalLivenessState.TEMPORAL_LIVE),
        passive_pad_consistent_spoof=(state == TemporalLivenessState.TEMPORAL_SPOOF),
        reason="Test temporal observation",
    )


class TestTemporalVisualization:
    def test_render_with_temporal_observations(self) -> None:
        viz = LivenessVisualizer(mode="detailed")
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        face = FaceDetection(
            bbox=BoundingBox(x1=100, y1=100, x2=200, y2=200),
            confidence=0.95,
            track_id=TrackId(1),
        )
        liveness_res = LivenessResult(
            score=0.9,
            confidence=0.9,
            state=LivenessState.LIVE,
            decision=PadDecision.BONA_FIDE,
            track_id=TrackId(1),
        )
        quality = FaceQuality(
            score=0.85,
            level=FaceQualityLevel.GOOD,
            is_usable=True,
        )
        t_obs = _make_temporal_obs(1, TemporalLivenessState.TEMPORAL_LIVE)

        rendered = viz.render(
            img.copy(),
            faces=[face],
            liveness_results=[liveness_res],
            qualities=[quality],
            temporal_observations=[t_obs],
        )

        assert rendered is not None
        assert rendered.shape == img.shape
        # Pixels where the card was drawn must not all be 0
        assert np.any(rendered != 0)

    def test_render_without_temporal_observations(self) -> None:
        viz = LivenessVisualizer(mode="detailed")
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        face = FaceDetection(
            bbox=BoundingBox(x1=100, y1=100, x2=200, y2=200),
            confidence=0.95,
            track_id=TrackId(1),
        )

        rendered = viz.render(img.copy(), faces=[face])
        assert rendered is not None
        assert np.any(rendered != 0)

    def test_resolve_status_temporal_spoof_override(self) -> None:
        viz = LivenessVisualizer()
        liveness_res = LivenessResult(
            score=0.88,
            confidence=0.9,
            state=LivenessState.LIVE,
            decision=PadDecision.BONA_FIDE,
            track_id=TrackId(1),
        )
        # Temporal spoof overrides Phase 5 bona fide!
        t_obs = _make_temporal_obs(1, TemporalLivenessState.TEMPORAL_SPOOF, score=0.20)

        status = viz._resolve_status(
            track_id=TrackId(1),
            fresh_result=liveness_res,
            quality=None,
            now=0.0,
            has_face=True,
            bbox=(100, 100, 200, 200),
            temporal_obs=t_obs,
        )

        assert status.decision == PadDecision.PRESENTATION_ATTACK
        assert status.security_state == DetectionSecurityState.NOT_LIVE
        assert status.temporal_state == TemporalLivenessState.TEMPORAL_SPOOF

    def test_resolve_status_temporal_collecting_pending(self) -> None:
        viz = LivenessVisualizer()
        liveness_res = LivenessResult(
            score=0.88,
            confidence=0.9,
            state=LivenessState.LIVE,
            decision=PadDecision.BONA_FIDE,
            track_id=TrackId(1),
        )
        t_obs = _make_temporal_obs(1, TemporalLivenessState.COLLECTING, score=0.50)

        status = viz._resolve_status(
            track_id=TrackId(1),
            fresh_result=liveness_res,
            quality=None,
            now=0.0,
            has_face=True,
            bbox=(100, 100, 200, 200),
            temporal_obs=t_obs,
        )

        assert status.security_state == DetectionSecurityState.PAD_PENDING
        assert status.status_text == "ANALYZING..."
        assert status.temporal_state == TemporalLivenessState.COLLECTING

    def test_resolve_security_status_direct(self) -> None:
        viz = LivenessVisualizer()
        liveness_res = LivenessResult(
            score=0.88,
            confidence=0.9,
            state=LivenessState.LIVE,
            decision=PadDecision.BONA_FIDE,
            track_id=TrackId(1),
        )

        # Both agree on live
        t_live = _make_temporal_obs(1, TemporalLivenessState.TEMPORAL_LIVE)
        sec1 = viz.resolve_security_status(
            TrackId(1),
            fresh_result=liveness_res,
            temporal_obs=t_live,
            has_face=True,
        )
        assert sec1.security_state == DetectionSecurityState.LIVE

        # Temporal says spoof -> NOT_LIVE
        t_spoof = _make_temporal_obs(1, TemporalLivenessState.TEMPORAL_SPOOF)
        sec2 = viz.resolve_security_status(
            TrackId(1),
            fresh_result=liveness_res,
            temporal_obs=t_spoof,
            has_face=True,
        )
        assert sec2.security_state == DetectionSecurityState.NOT_LIVE

        # Temporal still collecting -> PAD_PENDING
        t_coll = _make_temporal_obs(1, TemporalLivenessState.COLLECTING)
        sec3 = viz.resolve_security_status(
            TrackId(1),
            fresh_result=liveness_res,
            temporal_obs=t_coll,
            has_face=True,
        )
        assert sec3.security_state == DetectionSecurityState.PAD_PENDING
