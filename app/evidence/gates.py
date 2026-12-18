"""Phase 8 Evidence Fusion — Stage A Hard Decision Safety Gates.

Evaluates non-negotiable security gates before any score aggregation occurs.
Enforces fail-closed security invariants: presentation attack veto, contradiction
detection, lookalike ambiguity guards, quality checks, and staleness policies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from app.core.types import (
    EvidenceOverallState,
    EvidenceReasonCode,
    LivenessState,
    PadDecision,
    RecognitionState,
    TemporalLivenessState,
)
from app.evidence.history import TrackEvidenceHistory
from app.evidence.policy import EvidenceFusionPolicy
from app.evidence.types import EvidenceSnapshot


@dataclass(frozen=True)
class GateResult:
    """Outcome of Stage A Hard Decision Safety Gate evaluation."""

    passed: bool
    overall_state: Optional[EvidenceOverallState] = None
    reason_codes: list[EvidenceReasonCode] = field(default_factory=list)
    conflict_flags: list[str] = field(default_factory=list)
    reason_text: str = ""


class SafetyGates:
    """Stage A Safety Gates: Evaluates hard constraints before evidence aggregation."""

    def __init__(self, policy: EvidenceFusionPolicy) -> None:
        self.policy = policy

    def evaluate(
        self,
        snapshot: EvidenceSnapshot,
        history: TrackEvidenceHistory,
        now_mono: float,
    ) -> GateResult:
        """Run all Stage A safety gates in priority order.

        Gate Priority:
        1. Explicit Spoof Veto (Zero-trust: overrides high recognition)
        2. Contradiction / Cross-Modal Conflict
        3. Missing or Stale Critical Evidence
        4. Insufficient Video Quality
        5. Identity Ambiguity (Twin / Look-alike guard)
        6. Unknown Identity

        Returns:
            GateResult indicating whether all gates passed or which gate blocked the decision.
        """
        # -------------------------------------------------------------
        # Gate 1: Explicit Spoof Veto
        # -------------------------------------------------------------
        is_passive_spoof = (
            self.policy.reject_on_passive_spoof
            and snapshot.pad_decision == PadDecision.PRESENTATION_ATTACK
        ) or (snapshot.pad_state == LivenessState.SPOOF)

        is_temporal_spoof = (
            self.policy.reject_on_temporal_spoof
            and snapshot.temporal_state == TemporalLivenessState.TEMPORAL_SPOOF
        )

        if is_passive_spoof or is_temporal_spoof:
            reasons = []
            if is_passive_spoof:
                reasons.append(EvidenceReasonCode.PAD_SPOOF_DETECTED)
            if is_temporal_spoof:
                reasons.append(EvidenceReasonCode.TEMPORAL_SPOOF_DETECTED)

            return GateResult(
                passed=False,
                overall_state=EvidenceOverallState.SPOOF_BLOCKED,
                reason_codes=reasons,
                reason_text="Presentation attack or spoof detected; recognition confidence overridden.",
            )

        # -------------------------------------------------------------
        # Gate 2: Contradiction / Conflict Check
        # -------------------------------------------------------------
        # Passive PAD says SPOOF while Temporal says LIVE, or PAD_CONFLICT state
        has_pad_conflict = snapshot.temporal_state == TemporalLivenessState.PAD_CONFLICT
        has_direct_conflict = (
            snapshot.pad_decision == PadDecision.PRESENTATION_ATTACK
            and snapshot.temporal_state == TemporalLivenessState.TEMPORAL_LIVE
        ) or (
            snapshot.pad_decision == PadDecision.BONA_FIDE
            and snapshot.temporal_state == TemporalLivenessState.TEMPORAL_SPOOF
        )

        if has_pad_conflict or has_direct_conflict:
            flags = ["PAD_TEMPORAL_CONTRADICTION"]
            return GateResult(
                passed=False,
                overall_state=EvidenceOverallState.CONFLICT,
                reason_codes=[EvidenceReasonCode.CONFLICTING_EVIDENCE],
                conflict_flags=flags,
                reason_text="Contradictory liveness evidence between single-frame PAD and temporal dynamics.",
            )

        # -------------------------------------------------------------
        # Gate 3: Missing or Stale Critical Evidence
        # -------------------------------------------------------------
        # Staleness checks
        if snapshot.recognition_state != RecognitionState.NOT_EVALUATED and self.policy.is_snapshot_stale(snapshot, now_mono):
            return GateResult(
                passed=False,
                overall_state=EvidenceOverallState.INSUFFICIENT_EVIDENCE,
                reason_codes=[EvidenceReasonCode.STALE_RECOGNITION],
                reason_text="Recognition observation exceeds configured staleness TTL.",
            )

        if self.policy.require_passive_pad and self.policy.is_pad_stale(snapshot, now_mono):
            return GateResult(
                passed=False,
                overall_state=EvidenceOverallState.INSUFFICIENT_EVIDENCE,
                reason_codes=[EvidenceReasonCode.STALE_LIVENESS],
                reason_text="Passive PAD liveness evidence is missing or stale.",
            )

        if self.policy.require_temporal_liveness and self.policy.is_temporal_stale(snapshot, now_mono):
            return GateResult(
                passed=False,
                overall_state=EvidenceOverallState.INSUFFICIENT_EVIDENCE,
                reason_codes=[EvidenceReasonCode.TEMPORAL_LIVENESS_INSUFFICIENT],
                reason_text="Temporal liveness evidence is missing or stale.",
            )

        # -------------------------------------------------------------
        # Gate 4: Insufficient Video Quality
        # -------------------------------------------------------------
        if self.policy.require_quality:
            if not snapshot.is_usable_quality or snapshot.quality_score < self.policy.min_quality_score:
                return GateResult(
                    passed=False,
                    overall_state=EvidenceOverallState.INSUFFICIENT_EVIDENCE,
                    reason_codes=[EvidenceReasonCode.QUALITY_INSUFFICIENT],
                    reason_text=f"Face quality insufficient (score: {snapshot.quality_score:.2f} < {self.policy.min_quality_score:.2f}).",
                )

        # -------------------------------------------------------------
        # Gate 5: Identity Ambiguity (Twin / Look-alike Guard)
        # -------------------------------------------------------------
        if self.policy.reject_on_identity_ambiguity:
            if snapshot.recognition_state == RecognitionState.AMBIGUOUS:
                return GateResult(
                    passed=False,
                    overall_state=EvidenceOverallState.AMBIGUOUS,
                    reason_codes=[EvidenceReasonCode.IDENTITY_AMBIGUOUS, EvidenceReasonCode.IDENTITY_MARGIN_TOO_SMALL],
                    reason_text="Biometric look-alike ambiguity detected (separation margin below threshold).",
                )

        # -------------------------------------------------------------
        # Gate 6: Unknown Identity Rejection
        # -------------------------------------------------------------
        if self.policy.require_identity:
            if snapshot.recognition_state == RecognitionState.UNKNOWN or snapshot.student_id is None:
                return GateResult(
                    passed=False,
                    overall_state=EvidenceOverallState.UNKNOWN,
                    reason_codes=[EvidenceReasonCode.IDENTITY_UNKNOWN],
                    reason_text="Face is genuine/live but identity is unknown in enrollment gallery.",
                )

        # All hard security gates passed
        return GateResult(passed=True)
