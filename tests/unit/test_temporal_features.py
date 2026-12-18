"""Unit tests for Phase 6 temporal feature extraction and scoring."""

from datetime import datetime, timedelta, timezone
import pytest

from app.config.schema import TemporalLivenessConfig
from app.core.contracts import BoundingBox, TemporalObservationEntry
from app.core.types import PadDecision, TrackId
from app.temporal.features import (
    compute_temporal_evidence_scores,
    extract_bbox_motion,
    extract_frame_interval_stats,
    extract_pad_score_consistency,
    extract_pose_dynamics,
)


def _build_window(
    count: int = 10,
    cx_fn=lambda i: 100.0 + i * 1.5,
    cy_fn=lambda i: 100.0 + i * 0.8,
    yaw_fn=lambda i: (i % 3) * 1.2,
    pitch_fn=lambda i: (i % 2) * 0.9,
    pad_score_fn=lambda i: 0.85,
    pad_decision_fn=lambda i: PadDecision.BONA_FIDE,
    interval_ms: float = 100.0,
) -> list[TemporalObservationEntry]:
    t0 = datetime(2026, 9, 10, 10, 0, 0, tzinfo=timezone.utc)
    entries: list[TemporalObservationEntry] = []

    for i in range(count):
        cx = cx_fn(i)
        cy = cy_fn(i)
        bbox = BoundingBox(x1=cx - 25, y1=cy - 25, x2=cx + 25, y2=cy + 25)
        e = TemporalObservationEntry(
            track_id=TrackId(1),
            frame_id=i,
            timestamp=t0 + timedelta(milliseconds=i * interval_ms),
            face_bbox=bbox,
            detection_confidence=0.92,
            yaw=yaw_fn(i),
            pitch=pitch_fn(i),
            quality_score=0.85,
            quality_usable=True,
            passive_pad_score=pad_score_fn(i),
            passive_pad_decision=pad_decision_fn(i),
            frame_interval_ms=interval_ms if i > 0 else 0.0,
        )
        entries.append(e)

    return entries


class TestTemporalFeatures:
    def test_extract_bbox_motion_empty_and_single(self) -> None:
        assert extract_bbox_motion([]) == (0.0, 0.0, False)
        win_1 = _build_window(count=1)
        assert extract_bbox_motion(win_1) == (0.0, 0.0, False)

    def test_extract_bbox_motion_static_sequence(self) -> None:
        # Zero movement across 10 frames
        static_win = _build_window(count=10, cx_fn=lambda i: 100.0, cy_fn=lambda i: 100.0)
        mean_d, std_d, is_static = extract_bbox_motion(static_win)
        assert mean_d == 0.0
        assert std_d == 0.0
        assert is_static is True

    def test_extract_bbox_motion_moving_sequence(self) -> None:
        moving_win = _build_window(count=10, cx_fn=lambda i: 100.0 + i * 3.0, cy_fn=lambda i: 100.0 + i * 4.0)
        mean_d, std_d, is_static = extract_bbox_motion(moving_win)
        assert pytest.approx(mean_d, 0.1) == 5.0  # sqrt(3^2 + 4^2) = 5.0
        assert is_static is False

    def test_extract_pose_dynamics_rigid_vs_active(self) -> None:
        # Perfectly rigid pose (photo)
        rigid_win = _build_window(count=8, yaw_fn=lambda i: 0.0, pitch_fn=lambda i: 0.0)
        y_std, p_std, is_rigid = extract_pose_dynamics(rigid_win)
        assert y_std == 0.0
        assert p_std == 0.0
        assert is_rigid is True

        # Active head movement
        active_win = _build_window(count=8, yaw_fn=lambda i: float(i * 1.5), pitch_fn=lambda i: float(i * 0.8))
        y_std, p_std, is_rigid = extract_pose_dynamics(active_win)
        assert y_std > 1.0
        assert is_rigid is False

    def test_extract_pad_consistency(self) -> None:
        # All bona fide
        live_win = _build_window(count=10, pad_score_fn=lambda i: 0.85, pad_decision_fn=lambda i: PadDecision.BONA_FIDE)
        mean_s, std_s, frac_live, frac_spoof, is_live, is_spoof = extract_pad_score_consistency(live_win)
        assert frac_live == 1.0
        assert frac_spoof == 0.0
        assert is_live is True
        assert is_spoof is False

        # All presentation attack
        spoof_win = _build_window(count=10, pad_score_fn=lambda i: 0.15, pad_decision_fn=lambda i: PadDecision.PRESENTATION_ATTACK)
        mean_s, std_s, frac_live, frac_spoof, is_live, is_spoof = extract_pad_score_consistency(spoof_win)
        assert frac_live == 0.0
        assert frac_spoof == 1.0
        assert is_live is False
        assert is_spoof is True

    def test_extract_frame_interval_stats(self) -> None:
        win = _build_window(count=10, interval_ms=100.0)
        mean_ms, std_ms, fps = extract_frame_interval_stats(win)
        assert pytest.approx(mean_ms, 0.1) == 100.0
        assert pytest.approx(fps, 0.1) == 10.0

    def test_compute_temporal_evidence_scores_insufficient(self) -> None:
        config = TemporalLivenessConfig(min_observations=8)
        win = _build_window(count=4)
        live_s, spoof_s, unc, codes = compute_temporal_evidence_scores(win, config)
        assert live_s == 0.0
        assert unc == 1.0
        assert "insufficient_history" in codes

    def test_compute_temporal_evidence_scores_live_profile(self) -> None:
        config = TemporalLivenessConfig(min_observations=8)
        # Natural micro-motion, subtle head pose dynamic, consistent live PAD
        win = _build_window(
            count=12,
            cx_fn=lambda i: 100.0 + (i % 4) * 1.5,
            cy_fn=lambda i: 100.0 + (i % 3) * 1.0,
            yaw_fn=lambda i: (i % 4) * 0.8,
            pitch_fn=lambda i: (i % 3) * 0.6,
            pad_score_fn=lambda i: 0.88,
            pad_decision_fn=lambda i: PadDecision.BONA_FIDE,
        )
        live_s, spoof_s, unc, codes = compute_temporal_evidence_scores(win, config)
        assert live_s >= config.live_score_threshold
        assert spoof_s < 0.35
        assert unc < 0.50

    def test_compute_temporal_evidence_scores_static_photo(self) -> None:
        config = TemporalLivenessConfig(min_observations=8)
        # Static bbox, static pose, but mock passive PAD returned neutral 0.50
        win = _build_window(
            count=10,
            cx_fn=lambda i: 100.0,
            cy_fn=lambda i: 100.0,
            yaw_fn=lambda i: 0.0,
            pitch_fn=lambda i: 0.0,
            pad_score_fn=lambda i: 0.50,
            pad_decision_fn=lambda i: PadDecision.UNCERTAIN,
        )
        live_s, spoof_s, unc, codes = compute_temporal_evidence_scores(win, config)
        assert "suspicious_static_face" in codes
        assert "rigid_planar_pose" in codes
        assert spoof_s >= 0.70
