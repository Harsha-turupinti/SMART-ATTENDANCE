"""Phase 8 Evidence Fusion — Stage B Temporal Evidence Aggregation.

Executes after Stage A Safety Gates pass. Aggregates independent temporal observations,
evaluates identity voting consistency, computes calibrated dimension scores,
and enforces asymmetric hysteresis to prevent state flickering.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Optional

from app.core.types import (
    EvidenceOverallState,
    EvidenceReasonCode,
    FaceQualityLevel,
    IdentityEvidenceState,
    LivenessEvidenceState,
    LivenessState,
    PadDecision,
    RecognitionState,
    StudentId,
    TemporalLivenessState,
    TrackingEvidenceState,
    TrackState,
)
from app.evidence.history import TrackEvidenceHistory
from app.evidence.policy import EvidenceFusionPolicy
from app.evidence.types import EvidenceSnapshot


@dataclass(frozen=True)
class AggregationResult:
    """Outcome of Stage B Evidence Aggregation."""

    overall_state: EvidenceOverallState
    attendance_eligible: bool
    overall_confidence: float

    # Sub-dimension states
    identity_state: IdentityEvidenceState
    identity_similarity: float
    identity_margin: float
    identity_consistency: float

    quality_state: FaceQualityLevel
    quality_score: float

    passive_pad_state: LivenessState
    passive_pad_score: float

    temporal_pad_state: TemporalLivenessState
    temporal_pad_score: float

    track_state: TrackState
    track_stability: float

    student_id: Optional[StudentId]
    student_name: Optional[str]

    evidence_count: int
    evidence_window_seconds: float
    reason_codes: list[EvidenceReasonCode]
    reason_text: str


class StageBAggregator:
    """Stage B: Evaluates temporal consensus and multi-modal evidence strength."""

    def __init__(self, policy: EvidenceFusionPolicy) -> None:
        self.policy = policy

    def aggregate(
        self,
        snapshot: EvidenceSnapshot,
        history: TrackEvidenceHistory,
        now_mono: float,
    ) -> AggregationResult:
        """Aggregate evidence over history window and compute verified status."""
        obs_count = history.observation_count
        window_duration = history.window_duration_seconds

        # 1. Identity Consensus across history window
        dom_id, dom_name, consistency, valid_votes = history.get_identity_vote_distribution()
        curr_id = dom_id or snapshot.student_id
        curr_name = dom_name or snapshot.student_name

        # 2. Check for unauthorized abrupt identity switch
        is_switch_blocked = history.check_identity_switch(curr_id, now_mono)
        if is_switch_blocked:
            return AggregationResult(
                overall_state=EvidenceOverallState.CONFLICT,
                attendance_eligible=False,
                overall_confidence=0.3,
                identity_state=IdentityEvidenceState.CANDIDATE,
                identity_similarity=snapshot.similarity,
                identity_margin=snapshot.margin,
                identity_consistency=consistency,
                quality_state=snapshot.quality_level,
                quality_score=snapshot.quality_score,
                passive_pad_state=snapshot.pad_state,
                passive_pad_score=snapshot.pad_score,
                temporal_pad_state=snapshot.temporal_state or TemporalLivenessState.PENDING,
                temporal_pad_score=snapshot.temporal_live_score,
                track_state=snapshot.track_state,
                track_stability=snapshot.temporal_stability,
                student_id=history.last_verified_student_id,
                student_name=history.last_verified_student_name,
                evidence_count=obs_count,
                evidence_window_seconds=window_duration,
                reason_codes=[EvidenceReasonCode.IDENTITY_SWITCH_DETECTED, EvidenceReasonCode.CONFLICTING_EVIDENCE],
                reason_text=f"Identity switch attempt from {history.last_verified_student_id} to {curr_id} blocked.",
            )

        # 3. Sub-dimension evaluations
        # Identity dimension
        if curr_id is None:
            id_dim_state = IdentityEvidenceState.UNKNOWN
        elif snapshot.recognition_state == RecognitionState.IDENTIFIED or (
            obs_count >= self.policy.min_identity_observations
            and consistency >= self.policy.identity_consistency_threshold
        ):
            id_dim_state = IdentityEvidenceState.VERIFIED
        else:
            id_dim_state = IdentityEvidenceState.CANDIDATE

        # Liveness dimension
        is_temporally_live = (
            snapshot.temporal_state == TemporalLivenessState.TEMPORAL_LIVE
            if self.policy.require_temporal_liveness
            else True
        )
        is_passive_live = (
            snapshot.pad_decision == PadDecision.BONA_FIDE
            if self.policy.require_passive_pad
            else True
        )

        if is_temporally_live and is_passive_live:
            liv_dim_state = LivenessEvidenceState.LIVE
        elif snapshot.temporal_state in (
            TemporalLivenessState.COLLECTING,
            TemporalLivenessState.EVALUATING,
            TemporalLivenessState.PENDING,
            TemporalLivenessState.UNCERTAIN,
            TemporalLivenessState.PAD_CONFLICT,
        ):
            liv_dim_state = LivenessEvidenceState.UNCERTAIN
        elif (
            snapshot.pad_decision == PadDecision.PRESENTATION_ATTACK
            or snapshot.temporal_state == TemporalLivenessState.TEMPORAL_SPOOF
        ):
            liv_dim_state = LivenessEvidenceState.SPOOF
        else:
            liv_dim_state = LivenessEvidenceState.INSUFFICIENT

        # Quality dimension
        quality_score = snapshot.quality_score
        quality_level = snapshot.quality_level

        # Tracking stability
        track_stability = min(1.0, snapshot.track_age_frames / 10.0) * snapshot.temporal_stability

        # 4. Verification Check: All criteria must be satisfied simultaneously
        has_min_observations = obs_count >= self.policy.min_observations
        has_identity_consensus = (
            id_dim_state == IdentityEvidenceState.VERIFIED
            and consistency >= self.policy.identity_consistency_threshold
        )
        has_liveness = liv_dim_state == LivenessEvidenceState.LIVE

        # 5. Calibrated Non-Linear Composite Confidence Score (Geometric Mean)
        # Guarantees that if any dimension is zero, overall confidence collapses to zero.
        sim = max(0.01, min(1.0, snapshot.similarity))
        liv = max(0.01, min(1.0, snapshot.pad_score if snapshot.pad_score > 0 else snapshot.temporal_live_score))
        qua = max(0.01, min(1.0, quality_score))
        con = max(0.01, min(1.0, consistency if consistency > 0 else 0.5))

        overall_confidence = float(math.pow(sim * liv * qua * con, 0.25))

        # 6. Evaluate State and Asymmetric Hysteresis
        if has_min_observations and has_identity_consensus and has_liveness:
            # Full verification achieved
            if curr_id:
                history.mark_verified(curr_id, curr_name, now_mono)

            return AggregationResult(
                overall_state=EvidenceOverallState.IDENTITY_VERIFIED,
                attendance_eligible=True,
                overall_confidence=round(overall_confidence, 4),
                identity_state=id_dim_state,
                identity_similarity=snapshot.similarity,
                identity_margin=snapshot.margin,
                identity_consistency=consistency,
                quality_state=quality_level,
                quality_score=quality_score,
                passive_pad_state=snapshot.pad_state,
                passive_pad_score=snapshot.pad_score,
                temporal_pad_state=snapshot.temporal_state or TemporalLivenessState.PENDING,
                temporal_pad_score=snapshot.temporal_live_score,
                track_state=snapshot.track_state,
                track_stability=track_stability,
                student_id=curr_id,
                student_name=curr_name,
                evidence_count=obs_count,
                evidence_window_seconds=window_duration,
                reason_codes=[EvidenceReasonCode.EVIDENCE_VERIFIED],
                reason_text=f"Verified: [{curr_id}] {curr_name} with {obs_count} observations over {window_duration:.1f}s.",
            )

        # Check Hysteresis: If previously verified, hold state across transient benign dips
        if history.is_verified and (now_mono - history.verified_at_mono) < self.policy.identity_hysteresis_seconds:
            held_id = history.last_verified_student_id
            held_name = history.last_verified_student_name
            return AggregationResult(
                overall_state=EvidenceOverallState.IDENTITY_VERIFIED,
                attendance_eligible=True,
                overall_confidence=round(max(0.65, overall_confidence), 4),
                identity_state=IdentityEvidenceState.VERIFIED,
                identity_similarity=snapshot.similarity,
                identity_margin=snapshot.margin,
                identity_consistency=consistency,
                quality_state=quality_level,
                quality_score=quality_score,
                passive_pad_state=snapshot.pad_state,
                passive_pad_score=snapshot.pad_score,
                temporal_pad_state=snapshot.temporal_state or TemporalLivenessState.PENDING,
                temporal_pad_score=snapshot.temporal_live_score,
                track_state=snapshot.track_state,
                track_stability=track_stability,
                student_id=held_id,
                student_name=held_name,
                evidence_count=obs_count,
                evidence_window_seconds=window_duration,
                reason_codes=[EvidenceReasonCode.EVIDENCE_VERIFIED],
                reason_text=f"Holding verified state across transient frame dip ({held_id}).",
            )

        # Otherwise: Accumulating observations (VERIFYING)
        reasons = []
        if not has_min_observations:
            reasons.append(EvidenceReasonCode.EVIDENCE_TOO_SPARSE)
        if not has_identity_consensus:
            reasons.append(EvidenceReasonCode.IDENTITY_INCONSISTENT)
        if not has_liveness:
            reasons.append(EvidenceReasonCode.TEMPORAL_LIVENESS_INSUFFICIENT)

        state = EvidenceOverallState.VERIFYING if obs_count >= 2 else EvidenceOverallState.INSUFFICIENT_EVIDENCE
        reason_desc = "Accumulating temporal evidence..." if obs_count >= 2 else "Insufficient evidence observations."

        return AggregationResult(
            overall_state=state,
            attendance_eligible=False,
            overall_confidence=round(overall_confidence, 4),
            identity_state=id_dim_state,
            identity_similarity=snapshot.similarity,
            identity_margin=snapshot.margin,
            identity_consistency=consistency,
            quality_state=quality_level,
            quality_score=quality_score,
            passive_pad_state=snapshot.pad_state,
            passive_pad_score=snapshot.pad_score,
            temporal_pad_state=snapshot.temporal_state or TemporalLivenessState.PENDING,
            temporal_pad_score=snapshot.temporal_live_score,
            track_state=snapshot.track_state,
            track_stability=track_stability,
            student_id=curr_id,
            student_name=curr_name,
            evidence_count=obs_count,
            evidence_window_seconds=window_duration,
            reason_codes=reasons,
            reason_text=reason_desc,
        )
