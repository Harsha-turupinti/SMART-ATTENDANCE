"""Phase 9 Attendance Engine — Deterministic State Machine.

Enforces strict, deterministic state transitions for students and attendance sessions.
Guarantees fail-closed security properties:
  - RECOGNIZED != ATTENDANCE
  - Spoof attacks, ambiguities, and unknowns cannot transition to PRESENT
  - Temporary disappearances transition through grace periods before confirmed departure
  - Stale evidence expires gracefully without state flapping
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Optional

from app.core.contracts import AttendanceEvent, Evidence
from app.core.types import (
    AttendanceEventType,
    AttendanceReasonCode,
    AttendanceSessionState,
    AttendanceStatus,
    EvidenceOverallState,
    StudentAttendanceState,
)
from app.attendance.policy import AttendancePolicy
from app.attendance.record import StudentSessionRecord

logger = logging.getLogger(__name__)


class StudentAttendanceStateMachine:
    """Deterministic transition rules and lifecycle logic for student attendance."""

    # Explicit allowed state transition map
    _ALLOWED_TRANSITIONS: dict[StudentAttendanceState, set[StudentAttendanceState]] = {
        StudentAttendanceState.SESSION_NOT_STARTED: {
            StudentAttendanceState.OBSERVED,
            StudentAttendanceState.UNKNOWN,
            StudentAttendanceState.AMBIGUOUS,
            StudentAttendanceState.SPOOF_BLOCKED,
            StudentAttendanceState.INSUFFICIENT_EVIDENCE,
            StudentAttendanceState.FINALIZED,
        },
        StudentAttendanceState.OBSERVED: {
            StudentAttendanceState.OBSERVED,
            StudentAttendanceState.CANDIDATE,
            StudentAttendanceState.VERIFYING,
            StudentAttendanceState.PRESENT,
            StudentAttendanceState.INSUFFICIENT_EVIDENCE,
            StudentAttendanceState.UNKNOWN,
            StudentAttendanceState.AMBIGUOUS,
            StudentAttendanceState.SPOOF_BLOCKED,
            StudentAttendanceState.FINALIZED,
        },
        StudentAttendanceState.CANDIDATE: {
            StudentAttendanceState.CANDIDATE,
            StudentAttendanceState.VERIFYING,
            StudentAttendanceState.PRESENT,
            StudentAttendanceState.INSUFFICIENT_EVIDENCE,
            StudentAttendanceState.AMBIGUOUS,
            StudentAttendanceState.SPOOF_BLOCKED,
            StudentAttendanceState.FINALIZED,
        },
        StudentAttendanceState.VERIFYING: {
            StudentAttendanceState.VERIFYING,
            StudentAttendanceState.PRESENT,
            StudentAttendanceState.INSUFFICIENT_EVIDENCE,
            StudentAttendanceState.AMBIGUOUS,
            StudentAttendanceState.SPOOF_BLOCKED,
            StudentAttendanceState.FINALIZED,
        },
        StudentAttendanceState.PRESENT: {
            StudentAttendanceState.PRESENT,
            StudentAttendanceState.TEMPORARILY_UNOBSERVED,
            StudentAttendanceState.SPOOF_BLOCKED,
            StudentAttendanceState.FINALIZED,
        },
        StudentAttendanceState.TEMPORARILY_UNOBSERVED: {
            StudentAttendanceState.TEMPORARILY_UNOBSERVED,
            StudentAttendanceState.PRESENT,
            StudentAttendanceState.LEFT,
            StudentAttendanceState.SPOOF_BLOCKED,
            StudentAttendanceState.FINALIZED,
        },
        StudentAttendanceState.LEFT: {
            StudentAttendanceState.LEFT,
            StudentAttendanceState.PRESENT,  # Student returned late
            StudentAttendanceState.FINALIZED,
        },
        StudentAttendanceState.SPOOF_BLOCKED: {
            StudentAttendanceState.SPOOF_BLOCKED,
            StudentAttendanceState.CANDIDATE,  # Attack ended, genuine student observed
            StudentAttendanceState.FINALIZED,
        },
        StudentAttendanceState.UNKNOWN: {
            StudentAttendanceState.UNKNOWN,
            StudentAttendanceState.CANDIDATE,
            StudentAttendanceState.FINALIZED,
        },
        StudentAttendanceState.AMBIGUOUS: {
            StudentAttendanceState.AMBIGUOUS,
            StudentAttendanceState.CANDIDATE,
            StudentAttendanceState.FINALIZED,
        },
        StudentAttendanceState.INSUFFICIENT_EVIDENCE: {
            StudentAttendanceState.INSUFFICIENT_EVIDENCE,
            StudentAttendanceState.CANDIDATE,
            StudentAttendanceState.VERIFYING,
            StudentAttendanceState.PRESENT,
            StudentAttendanceState.FINALIZED,
        },
        StudentAttendanceState.FINALIZED: set(),  # Terminal state
    }

    @classmethod
    def can_transition(
        cls,
        current_state: StudentAttendanceState,
        new_state: StudentAttendanceState,
    ) -> bool:
        """Check whether a transition between two student states is permitted."""
        allowed = cls._ALLOWED_TRANSITIONS.get(current_state, set())
        return new_state in allowed

    @classmethod
    def evaluate_evidence(
        cls,
        record: StudentSessionRecord,
        evidence: Evidence,
        policy: AttendancePolicy,
        now: datetime,
    ) -> Optional[AttendanceEvent]:
        """Evaluate incoming Phase 8 evidence against attendance policy.

        Returns:
            An AttendanceEvent if a state transition occurred, otherwise None.
        """
        # Check for evidence staleness
        if policy.is_evidence_stale(evidence, now):
            logger.debug("Evidence for student %s is stale; ignoring", record.student_id)
            return None

        # Record observation in student domain record
        record.record_evidence_observation(evidence, now)

        # -------------------------------------------------------------
        # Security Gate 1: Presentation Attack / Spoof Veto
        # -------------------------------------------------------------
        if (
            evidence.overall_state == EvidenceOverallState.SPOOF_BLOCKED
            or (policy.reject_on_spoof and evidence.passive_pad_score <= 0.2 and evidence.overall_score == 0.0)
        ):
            if record.state != StudentAttendanceState.SPOOF_BLOCKED:
                return record.transition_state(
                    new_state=StudentAttendanceState.SPOOF_BLOCKED,
                    new_status=AttendanceStatus.REVIEW_REQUIRED,
                    event_type=AttendanceEventType.SPOOF_BLOCKED,
                    reason_codes=[AttendanceReasonCode.SPOOF_ATTACK_DETECTED],
                    now=now,
                    evidence=evidence,
                )
            return None

        # -------------------------------------------------------------
        # Security Gate 2: Ambiguity / Look-alike Veto
        # -------------------------------------------------------------
        if evidence.overall_state == EvidenceOverallState.AMBIGUOUS:
            if record.state not in (StudentAttendanceState.PRESENT, StudentAttendanceState.AMBIGUOUS):
                return record.transition_state(
                    new_state=StudentAttendanceState.AMBIGUOUS,
                    new_status=AttendanceStatus.REVIEW_REQUIRED,
                    event_type=AttendanceEventType.AMBIGUOUS_REJECTED,
                    reason_codes=[AttendanceReasonCode.IDENTITY_AMBIGUOUS],
                    now=now,
                    evidence=evidence,
                )
            return None

        # -------------------------------------------------------------
        # Security Gate 3: Unknown Person Veto
        # -------------------------------------------------------------
        if evidence.overall_state == EvidenceOverallState.UNKNOWN or evidence.student_id is None:
            if record.state not in (StudentAttendanceState.PRESENT, StudentAttendanceState.UNKNOWN):
                return record.transition_state(
                    new_state=StudentAttendanceState.UNKNOWN,
                    new_status=AttendanceStatus.UNKNOWN,
                    event_type=AttendanceEventType.UNKNOWN_REJECTED,
                    reason_codes=[AttendanceReasonCode.IDENTITY_UNKNOWN],
                    now=now,
                    evidence=evidence,
                )
            return None

        # -------------------------------------------------------------
        # Security Gate 4: Insufficient Evidence / Quality
        # -------------------------------------------------------------
        if not evidence.attendance_eligible or evidence.overall_state != EvidenceOverallState.IDENTITY_VERIFIED:
            # If already PRESENT, hold state across transient single-frame drops (hysteresis)
            if record.state in (StudentAttendanceState.PRESENT, StudentAttendanceState.TEMPORARILY_UNOBSERVED):
                return None

            if record.state not in (StudentAttendanceState.CANDIDATE, StudentAttendanceState.VERIFYING):
                return record.transition_state(
                    new_state=StudentAttendanceState.INSUFFICIENT_EVIDENCE,
                    new_status=AttendanceStatus.UNKNOWN,
                    event_type=AttendanceEventType.STUDENT_OBSERVED,
                    reason_codes=[AttendanceReasonCode.EVIDENCE_INSUFFICIENT],
                    now=now,
                    evidence=evidence,
                )
            return None

        # -------------------------------------------------------------
        # Positive Evidence Evaluation & Temporal Persistence
        # -------------------------------------------------------------
        # Student returned from temporary absence?
        if record.state == StudentAttendanceState.TEMPORARILY_UNOBSERVED:
            return record.transition_state(
                new_state=StudentAttendanceState.PRESENT,
                new_status=AttendanceStatus.PRESENT,
                event_type=AttendanceEventType.STUDENT_RETURNED,
                reason_codes=[AttendanceReasonCode.EVIDENCE_SUFFICIENT],
                now=now,
                evidence=evidence,
            )

        if record.state == StudentAttendanceState.LEFT:
            # Re-entry after departure
            return record.transition_state(
                new_state=StudentAttendanceState.PRESENT,
                new_status=AttendanceStatus.PRESENT,
                event_type=AttendanceEventType.STUDENT_RETURNED,
                reason_codes=[AttendanceReasonCode.LATE_ARRIVAL_RECORDED, AttendanceReasonCode.EVIDENCE_SUFFICIENT],
                now=now,
                evidence=evidence,
            )

        if record.state == StudentAttendanceState.PRESENT:
            # Already present, sustain state
            return None

        # Check temporal verification thresholds
        is_verified = policy.meets_verification_criteria(
            valid_observations=record.valid_observation_count,
            duration_seconds=record.total_observed_duration,
            identity_consistency=record.identity_consistency,
            evidence_score=record.confidence_score,
        )

        if is_verified:
            # Transition to PRESENT
            reasons = [
                AttendanceReasonCode.EVIDENCE_SUFFICIENT,
                AttendanceReasonCode.OBSERVATION_COUNT_SATISFIED,
                AttendanceReasonCode.TEMPORAL_DURATION_SATISFIED,
            ]
            return record.transition_state(
                new_state=StudentAttendanceState.PRESENT,
                new_status=AttendanceStatus.PRESENT,
                event_type=AttendanceEventType.STUDENT_PRESENT,
                reason_codes=reasons,
                now=now,
                evidence=evidence,
            )

        # Progress through CANDIDATE -> VERIFYING
        if record.valid_observation_count >= 2 and record.state != StudentAttendanceState.VERIFYING:
            return record.transition_state(
                new_state=StudentAttendanceState.VERIFYING,
                new_status=AttendanceStatus.UNKNOWN,
                event_type=AttendanceEventType.STUDENT_VERIFYING,
                reason_codes=[AttendanceReasonCode.OBSERVATION_COUNT_SATISFIED],
                now=now,
                evidence=evidence,
            )
        elif record.state not in (StudentAttendanceState.CANDIDATE, StudentAttendanceState.VERIFYING):
            return record.transition_state(
                new_state=StudentAttendanceState.CANDIDATE,
                new_status=AttendanceStatus.UNKNOWN,
                event_type=AttendanceEventType.STUDENT_CANDIDATE,
                reason_codes=[AttendanceReasonCode.OBSERVATION_COUNT_SATISFIED],
                now=now,
                evidence=evidence,
            )

        return None

    @classmethod
    def evaluate_timeouts(
        cls,
        record: StudentSessionRecord,
        policy: AttendancePolicy,
        now: datetime,
    ) -> Optional[AttendanceEvent]:
        """Evaluate absence duration timeouts for a student.

        Transitions:
          PRESENT -> TEMPORARILY_UNOBSERVED (after grace period)
          TEMPORARILY_UNOBSERVED -> LEFT (after departure timeout)
        """
        if record.last_observed_at is None:
            return None

        # Case 1: Student is PRESENT, but hasn't been observed recently
        if record.state == StudentAttendanceState.PRESENT:
            if policy.is_grace_period_expired(record.last_observed_at, now):
                return record.transition_state(
                    new_state=StudentAttendanceState.TEMPORARILY_UNOBSERVED,
                    new_status=AttendanceStatus.PRESENT,  # Still considered present during temporary grace
                    event_type=AttendanceEventType.STUDENT_TEMPORARILY_UNOBSERVED,
                    reason_codes=[AttendanceReasonCode.TEMPORARY_OCCLUSION_GRACE],
                    now=now,
                )

        # Case 2: Student is TEMPORARILY_UNOBSERVED and departure timeout expires
        elif record.state == StudentAttendanceState.TEMPORARILY_UNOBSERVED:
            if policy.is_departure_timeout(record.last_observed_at, now):
                return record.transition_state(
                    new_state=StudentAttendanceState.LEFT,
                    new_status=AttendanceStatus.ABSENT,
                    event_type=AttendanceEventType.STUDENT_LEFT,
                    reason_codes=[AttendanceReasonCode.DEPARTURE_TIMEOUT_EXCEEDED],
                    now=now,
                )

        return None


class SessionLifecycleStateMachine:
    """Enforces valid lifecycle transitions for an attendance session."""

    _ALLOWED_SESSION_TRANSITIONS: dict[AttendanceSessionState, set[AttendanceSessionState]] = {
        AttendanceSessionState.IDLE: {
            AttendanceSessionState.STARTING,
            AttendanceSessionState.ACTIVE,
        },
        AttendanceSessionState.STARTING: {
            AttendanceSessionState.ACTIVE,
            AttendanceSessionState.IDLE,
        },
        AttendanceSessionState.ACTIVE: {
            AttendanceSessionState.PAUSED,
            AttendanceSessionState.FINALIZING,
            AttendanceSessionState.FINALIZED,
        },
        AttendanceSessionState.PAUSED: {
            AttendanceSessionState.ACTIVE,
            AttendanceSessionState.FINALIZING,
            AttendanceSessionState.FINALIZED,
        },
        AttendanceSessionState.FINALIZING: {
            AttendanceSessionState.FINALIZED,
        },
        AttendanceSessionState.FINALIZED: {
            AttendanceSessionState.IDLE,  # Reset
        },
    }

    @classmethod
    def can_transition(
        cls,
        current: AttendanceSessionState,
        target: AttendanceSessionState,
    ) -> bool:
        allowed = cls._ALLOWED_SESSION_TRANSITIONS.get(current, set())
        return target in allowed
