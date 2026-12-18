"""Hysteresis state machine for temporal liveness decision making.

Enforces multi-frame evidence confirmation, hysteresis damping against flicker,
and fail-closed security transitions across track lifecycles.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from app.config.schema import TemporalLivenessConfig
from app.core.contracts import TemporalObservationEntry
from app.core.types import PadDecision, TemporalLivenessState, TrackStability
from app.temporal.features import (
    compute_temporal_evidence_scores,
    extract_bbox_motion,
    extract_pad_score_consistency,
    extract_pose_dynamics,
)


class TemporalStateMachine:
    """Manages the state transitions for a single track's temporal evidence.

    States:
    - PENDING: No observations yet.
    - COLLECTING: Accumulating observations, below min_observations.
    - EVALUATING: Computing trajectory decision.
    - TEMPORAL_LIVE: Multi-signal confirmation sustained over consecutive windows.
    - TEMPORAL_SPOOF: Persistent presentation attack or rigid static photo detected.
    - UNCERTAIN: Ambiguous trajectory or score margin insufficient.
    - INSUFFICIENT_HISTORY: Insufficient observations for evaluation.
    - INSUFFICIENT_QUALITY: Observations blocked by face quality gates.
    - TRACK_UNSTABLE: Track association lost or recovering.
    - PAD_CONFLICT: Passive PAD and temporal dynamics strongly contradict.
    """

    def __init__(self, config: TemporalLivenessConfig) -> None:
        self._config = config
        self._state: TemporalLivenessState = TemporalLivenessState.PENDING
        self._stability: TrackStability = TrackStability.NEW
        self._consecutive_live_count: int = 0
        self._consecutive_spoof_count: int = 0
        self._last_evaluation_time: Optional[datetime] = None
        self._last_live_confirmation_time: Optional[datetime] = None
        self._latest_live_score: float = 0.0
        self._latest_spoof_score: float = 0.0
        self._latest_uncertainty: float = 1.0
        self._latest_reason: str = "Initialized"
        self._latest_reason_codes: list[str] = []

    @property
    def state(self) -> TemporalLivenessState:
        return self._state

    @property
    def stability(self) -> TrackStability:
        return self._stability

    @property
    def live_score(self) -> float:
        return self._latest_live_score

    @property
    def spoof_score(self) -> float:
        return self._latest_spoof_score

    @property
    def uncertainty(self) -> float:
        return self._latest_uncertainty

    @property
    def reason(self) -> str:
        return self._latest_reason

    @property
    def reason_codes(self) -> list[str]:
        return list(self._latest_reason_codes)

    def mark_unstable(self) -> None:
        """Mark track as unstable after a tracking anomaly or occlusion."""
        self._stability = TrackStability.UNSTABLE
        self._consecutive_live_count = 0
        if self._state == TemporalLivenessState.TEMPORAL_LIVE:
            self._state = TemporalLivenessState.TRACK_UNSTABLE
            self._latest_reason = "Track stability compromised"

    def mark_recovering(self) -> None:
        """Mark track as recovering after re-acquisition."""
        self._stability = TrackStability.RECOVERING

    def reset(self) -> None:
        """Reset state machine for a track."""
        self._state = TemporalLivenessState.PENDING
        self._stability = TrackStability.NEW
        self._consecutive_live_count = 0
        self._consecutive_spoof_count = 0
        self._last_evaluation_time = None
        self._last_live_confirmation_time = None
        self._latest_live_score = 0.0
        self._latest_spoof_score = 0.0
        self._latest_uncertainty = 1.0
        self._latest_reason = "Reset"
        self._latest_reason_codes.clear()

    def update(
        self,
        window: list[TemporalObservationEntry],
        eval_timestamp: datetime,
    ) -> TemporalLivenessState:
        """Evaluate the window and update state machine transitions.

        Args:
            window: Rolling window of observations for this track.
            eval_timestamp: Current timestamp of evaluation.

        Returns:
            The resulting TemporalLivenessState.
        """
        # Check TTL expiration since last evaluation
        eval_utc = eval_timestamp if eval_timestamp.tzinfo else eval_timestamp.replace(tzinfo=timezone.utc)
        if self._last_evaluation_time is not None:
            last_utc = self._last_evaluation_time if self._last_evaluation_time.tzinfo else self._last_evaluation_time.replace(tzinfo=timezone.utc)
            gap_seconds = (eval_utc - last_utc).total_seconds()
            if gap_seconds > self._config.result_ttl_seconds:
                self._state = TemporalLivenessState.COLLECTING
                self._consecutive_live_count = 0
                self._stability = TrackStability.RECOVERING

        self._last_evaluation_time = eval_utc

        # 1. Check window observation density
        count = len(window)
        if count == 0:
            self._state = TemporalLivenessState.PENDING
            self._latest_reason = "No observations in window"
            self._latest_reason_codes = ["no_observations"]
            return self._state

        if count < self._config.min_observations:
            self._state = TemporalLivenessState.COLLECTING
            self._stability = TrackStability.NEW if self._stability == TrackStability.NEW else TrackStability.RECOVERING
            self._latest_reason = f"Collecting temporal observations ({count}/{self._config.min_observations})"
            self._latest_reason_codes = ["collecting_history"]
            return self._state

        # Check if all observations failed quality gate
        usable_count = sum(1 for e in window if e.quality_usable)
        if usable_count == 0:
            self._state = TemporalLivenessState.INSUFFICIENT_QUALITY
            self._latest_reason = "Face quality insufficient across temporal window"
            self._latest_reason_codes = ["quality_insufficient"]
            return self._state

        # 2. Window has enough data — compute features & evidence
        live_score, spoof_score, uncertainty, reason_codes = compute_temporal_evidence_scores(
            window, self._config
        )
        self._latest_live_score = live_score
        self._latest_spoof_score = spoof_score
        self._latest_uncertainty = uncertainty
        self._latest_reason_codes = reason_codes

        # Check PAD consistency
        _, _, _, _, is_cons_live, is_cons_spoof = extract_pad_score_consistency(
            window,
            min_frames=self._config.min_pad_consistent_frames,
            live_fraction_threshold=self._config.live_pad_fraction_threshold,
            spoof_fraction_threshold=self._config.spoof_pad_fraction_threshold,
        )

        latest_pad = window[-1].passive_pad_decision

        # 3. State transitions with asymmetric hysteresis damping
        # Track stability promotion
        if self._stability in (TrackStability.NEW, TrackStability.RECOVERING) and count >= self._config.min_observations:
            self._stability = TrackStability.STABLE

        # Attack / Spoof conditions
        is_attack_score = spoof_score >= (1.0 - self._config.spoof_score_threshold)
        is_attack = is_cons_spoof or is_attack_score or (latest_pad == PadDecision.PRESENTATION_ATTACK)

        if is_attack:
            self._consecutive_spoof_count += 1
            self._consecutive_live_count = 0

            # Conflict resolution: if the current frame reports BONA_FIDE (or is_cons_live)
            # while temporal trajectory or metrics indicate spoof:
            if latest_pad == PadDecision.BONA_FIDE or is_cons_live:
                self._state = TemporalLivenessState.PAD_CONFLICT
                self._latest_reason = "Passive PAD bona fide conflicts with temporal spoof evidence"
                return self._state

            # Confirmed presentation attack
            is_verified_attack = is_cons_spoof or (latest_pad == PadDecision.PRESENTATION_ATTACK)
            required_spoof = getattr(self._config, "consecutive_spoof_required", 2)
            if is_verified_attack or self._consecutive_spoof_count >= required_spoof:
                self._state = TemporalLivenessState.TEMPORAL_SPOOF
                self._latest_reason = "Consistent temporal spoof evidence (photo/screen/planar)"
                return self._state
            else:
                self._state = TemporalLivenessState.UNCERTAIN
                self._latest_reason = (
                    f"Suspicious trajectory accumulating ({self._consecutive_spoof_count}/{required_spoof} spoof windows)"
                )
                return self._state

        # Live conditions
        if live_score >= self._config.live_score_threshold and uncertainty < 0.65:
            self._consecutive_live_count += 1
            self._consecutive_spoof_count = 0

            if self._consecutive_live_count >= self._config.consecutive_live_required:
                self._state = TemporalLivenessState.TEMPORAL_LIVE
                self._last_live_confirmation_time = eval_utc
                self._latest_reason = (
                    f"Temporal live confirmed ({self._consecutive_live_count} consecutive windows, score={live_score:.2f})"
                )
            else:
                self._state = TemporalLivenessState.EVALUATING
                self._latest_reason = (
                    f"Evidence accumulating ({self._consecutive_live_count}/{self._config.consecutive_live_required} live windows)"
                )
            return self._state

        # Ambiguous or in-between scores:
        # Check Hysteresis: If this track was already TEMPORAL_LIVE and passive PAD is still BONA_FIDE,
        # hold TEMPORAL_LIVE across transient motion pauses rather than dropping to UNCERTAIN.
        decay_sec = getattr(self._config, "live_hysteresis_decay_seconds", 3.0)
        time_since_live = (
            (eval_utc - self._last_live_confirmation_time).total_seconds()
            if self._last_live_confirmation_time is not None
            else 999.0
        )

        if (
            self._state == TemporalLivenessState.TEMPORAL_LIVE
            and time_since_live <= decay_sec
            and (latest_pad == PadDecision.BONA_FIDE or is_cons_live)
            and spoof_score < 0.50
        ):
            self._consecutive_spoof_count = 0
            self._latest_reason = f"Holding temporal live across motion pause ({time_since_live:.1f}s / {decay_sec:.1f}s)"
            return self._state

        # Otherwise: Ambiguous or in-between scores decay to UNCERTAIN
        self._consecutive_live_count = max(0, self._consecutive_live_count - 1)
        self._consecutive_spoof_count = 0
        self._state = TemporalLivenessState.UNCERTAIN
        self._latest_reason = f"Temporal evidence uncertain (live={live_score:.2f}, spoof={spoof_score:.2f}, unc={uncertainty:.2f})"
        return self._state
