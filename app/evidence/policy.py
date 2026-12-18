"""Phase 8 Evidence Fusion — Security & Evaluation Policy.

Wraps configuration, enforces validation rules, and encapsulates TTL / staleness
logic for each biometric evidence dimension.
"""

from __future__ import annotations

from typing import Optional

from app.config.schema import EvidenceConfig
from app.evidence.types import EvidenceSnapshot


class EvidenceFusionPolicy:
    """Encapsulates biometric evidence fusion policies, TTLs, and thresholds."""

    def __init__(self, config: Optional[EvidenceConfig] = None) -> None:
        self._config = config or EvidenceConfig()

    @property
    def config(self) -> EvidenceConfig:
        return self._config

    @property
    def policy_version(self) -> str:
        return self._config.policy_version

    @property
    def fusion_version(self) -> str:
        return self._config.fusion_version

    # Security requirement flags
    @property
    def require_identity(self) -> bool:
        return self._config.require_identity

    @property
    def require_passive_pad(self) -> bool:
        return self._config.require_passive_pad or self._config.require_liveness

    @property
    def require_temporal_liveness(self) -> bool:
        return self._config.require_temporal_liveness

    @property
    def require_quality(self) -> bool:
        return self._config.require_quality

    # Hard gate veto flags
    @property
    def reject_on_passive_spoof(self) -> bool:
        return self._config.reject_on_passive_spoof

    @property
    def reject_on_temporal_spoof(self) -> bool:
        return self._config.reject_on_temporal_spoof

    @property
    def reject_on_identity_ambiguity(self) -> bool:
        return self._config.reject_on_identity_ambiguity

    @property
    def reject_on_missing_critical_evidence(self) -> bool:
        return self._config.reject_on_missing_critical_evidence

    # Numeric thresholds
    @property
    def min_observations(self) -> int:
        return max(1, self._config.min_observations)

    @property
    def min_identity_observations(self) -> int:
        return max(1, self._config.min_identity_observations)

    @property
    def min_liveness_observations(self) -> int:
        return max(1, self._config.min_liveness_observations)

    @property
    def confidence_threshold(self) -> float:
        return self._config.confidence_threshold

    @property
    def identity_consistency_threshold(self) -> float:
        return self._config.identity_consistency_threshold

    @property
    def min_quality_score(self) -> float:
        return self._config.min_quality_score

    # Temporal windows and TTLs
    @property
    def temporal_window_seconds(self) -> float:
        return self._config.temporal_window_seconds

    @property
    def stale_evidence_ttl_seconds(self) -> float:
        return self._config.stale_evidence_ttl_seconds

    @property
    def min_observation_interval_seconds(self) -> float:
        return self._config.min_observation_interval_seconds

    @property
    def max_observations_per_track(self) -> int:
        return self._config.max_observations_per_track

    @property
    def identity_hysteresis_seconds(self) -> float:
        return self._config.identity_hysteresis_seconds

    @property
    def contradiction_threshold(self) -> int:
        return self._config.contradiction_threshold

    # Staleness check helpers
    def is_snapshot_stale(self, snapshot: EvidenceSnapshot, now_mono: float) -> bool:
        """Check if an evidence snapshot exceeds the configured TTL."""
        age = now_mono - snapshot.monotonic_time
        return age > self.stale_evidence_ttl_seconds

    def is_pad_stale(self, snapshot: EvidenceSnapshot, now_mono: float) -> bool:
        """Check if passive PAD evidence is stale."""
        if snapshot.pad_decision is None:
            return True
        age = now_mono - snapshot.monotonic_time
        return age > self.stale_evidence_ttl_seconds

    def is_temporal_stale(self, snapshot: EvidenceSnapshot, now_mono: float) -> bool:
        """Check if temporal PAD evidence is stale."""
        if snapshot.temporal_state is None:
            return True
        age = now_mono - snapshot.monotonic_time
        return age > self.stale_evidence_ttl_seconds
