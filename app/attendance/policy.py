"""Phase 9 Attendance Engine — Attendance Policy.

Centralizes, validates, and evaluates attendance business rules, observation
requirements, temporal grace periods, departure timeouts, and security policies.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from app.config.schema import AttendanceConfig
from app.core.contracts import Evidence
from app.core.types import AttendanceMode, EvidenceOverallState


class AttendancePolicy:
    """Encapsulates attendance decision policy and temporal thresholds."""

    def __init__(self, config: Optional[AttendanceConfig] = None) -> None:
        self._config = config or AttendanceConfig()

    @classmethod
    def from_config(cls, config: Optional[AttendanceConfig] = None) -> AttendancePolicy:
        """Create an AttendancePolicy from an AttendanceConfig instance."""
        return cls(config)

    @property
    def config(self) -> AttendanceConfig:
        return self._config

    @property
    def policy_version(self) -> str:
        return self._config.policy_version

    @property
    def engine_version(self) -> str:
        return self._config.engine_version

    @property
    def mode(self) -> AttendanceMode:
        mode_str = self._config.mode.lower()
        if mode_str in ("quick", "one_click"):
            return AttendanceMode.QUICK
        return AttendanceMode.CONTINUOUS

    # One-Click / Quick Settings
    @property
    def one_click_window_seconds(self) -> float:
        return float(self._config.quick.observation_window_seconds)

    @property
    def one_click_auto_finalize(self) -> bool:
        return self._config.quick.auto_finalize

    # Continuous Settings
    @property
    def temporary_unobserved_grace_seconds(self) -> float:
        return float(self._config.continuous.temporary_unobserved_grace_seconds)

    @property
    def departure_timeout_seconds(self) -> float:
        return float(self._config.continuous.departure_timeout_seconds)

    @property
    def late_arrival_enabled(self) -> bool:
        return self._config.continuous.late_arrival_enabled

    @property
    def departure_detection_enabled(self) -> bool:
        return self._config.continuous.departure_detection_enabled

    @property
    def re_verification_interval_seconds(self) -> float:
        return float(self._config.continuous.re_verification_interval_seconds)

    # Verification Thresholds
    @property
    def min_valid_observations(self) -> int:
        return max(1, self._config.verification.min_valid_observations)

    @property
    def min_evidence_duration_seconds(self) -> float:
        return max(0.0, self._config.verification.min_evidence_duration_seconds)

    @property
    def min_identity_consistency(self) -> float:
        return self._config.verification.min_identity_consistency

    @property
    def min_evidence_score(self) -> float:
        return self._config.verification.min_evidence_score

    @property
    def max_evidence_age_seconds(self) -> float:
        return self._config.verification.max_evidence_age_seconds

    # Security Policies
    @property
    def require_bona_fide(self) -> bool:
        return self._config.security.require_bona_fide

    @property
    def require_temporal_live(self) -> bool:
        return self._config.security.require_temporal_live

    @property
    def reject_on_spoof(self) -> bool:
        return self._config.security.reject_on_spoof

    @property
    def reject_on_ambiguity(self) -> bool:
        return self._config.security.reject_on_ambiguity

    @property
    def fail_closed(self) -> bool:
        return self._config.security.fail_closed

    # Policy Check Helpers
    def is_evidence_stale(self, evidence: Evidence, now: datetime) -> bool:
        """Return True if evidence timestamp exceeds max_evidence_age_seconds."""
        if evidence.timestamp is None:
            return False
        age = (now - evidence.timestamp).total_seconds()
        return age > self.max_evidence_age_seconds

    def is_one_click_expired(self, session_start: datetime, now: datetime) -> bool:
        """Return True if one-click observation window has elapsed."""
        elapsed = (now - session_start).total_seconds()
        return elapsed >= self.one_click_window_seconds

    def is_grace_period_expired(self, last_seen: datetime, now: datetime) -> bool:
        """Return True if absence duration exceeds the temporary grace period."""
        elapsed = (now - last_seen).total_seconds()
        return elapsed >= self.temporary_unobserved_grace_seconds

    def is_departure_timeout(self, last_seen: datetime, now: datetime) -> bool:
        """Return True if absence duration exceeds the confirmed departure timeout."""
        if not self.departure_detection_enabled:
            return False
        elapsed = (now - last_seen).total_seconds()
        return elapsed >= self.departure_timeout_seconds

    def meets_verification_criteria(
        self,
        valid_observations: int,
        duration_seconds: float,
        identity_consistency: float,
        evidence_score: float,
    ) -> bool:
        """Check whether accumulated temporal metrics satisfy verification requirements."""
        return (
            valid_observations >= self.min_valid_observations
            and duration_seconds >= self.min_evidence_duration_seconds
            and identity_consistency >= self.min_identity_consistency
            and evidence_score >= self.min_evidence_score
        )

    def is_evidence_eligible(self, evidence: Evidence) -> bool:
        """Check if incoming Phase 8 evidence meets security eligibility for attendance."""
        if not evidence.attendance_eligible:
            return False
        if evidence.overall_state != EvidenceOverallState.IDENTITY_VERIFIED:
            return False
        if evidence.student_id is None:
            return False
        if self.reject_on_spoof and evidence.overall_state == EvidenceOverallState.SPOOF_BLOCKED:
            return False
        if self.reject_on_ambiguity and evidence.overall_state == EvidenceOverallState.AMBIGUOUS:
            return False
        return True
