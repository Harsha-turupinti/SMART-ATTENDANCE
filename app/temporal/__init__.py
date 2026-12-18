"""Temporal liveness and presentation attack detection module (Phase 6)."""

from app.temporal.buffer import TemporalBuffer
from app.temporal.features import (
    compute_temporal_evidence_scores,
    extract_bbox_motion,
    extract_frame_interval_stats,
    extract_pad_score_consistency,
    extract_pose_dynamics,
)
from app.temporal.provider import TemporalLivenessProvider
from app.temporal.state_machine import TemporalStateMachine

__all__ = [
    "TemporalBuffer",
    "TemporalStateMachine",
    "TemporalLivenessProvider",
    "extract_bbox_motion",
    "extract_pose_dynamics",
    "extract_pad_score_consistency",
    "extract_frame_interval_stats",
    "compute_temporal_evidence_scores",
]
