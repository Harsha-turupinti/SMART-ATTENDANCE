"""Core type definitions — enums and type aliases.

All enums used across the system are defined here to prevent circular imports
and provide a single source of truth for state/status values.
"""

from __future__ import annotations

from enum import Enum, auto
from typing import NewType


# ---------------------------------------------------------------------------
# Identity types — Track ID and Student ID are NEVER interchangeable
# ---------------------------------------------------------------------------

TrackId = NewType("TrackId", int)
"""Vision-system track identifier. Assigned by the tracker, ephemeral."""

StudentId = NewType("StudentId", str)
"""Identity-system student identifier. Permanent, from enrollment database."""


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class PersonState(str, Enum):
    """State machine states for a tracked person.

    See ``app.core.state.StateMachine`` for valid transitions.
    """

    NEW = "new"
    TRACKING = "tracking"
    FACE_DETECTED = "face_detected"
    QUALITY_CHECK = "quality_check"
    LOW_QUALITY = "low_quality"
    LIVENESS_PENDING = "liveness_pending"
    LIVENESS_EVALUATING = "liveness_evaluating"
    LIVE_CANDIDATE = "live_candidate"
    LIVE_CONFIRMED = "live_confirmed"
    IDENTITY_PENDING = "identity_pending"
    IDENTITY_CONFIRMED = "identity_confirmed"
    ATTENDANCE_MARKED = "attendance_marked"
    SPOOF_SUSPECTED = "spoof_suspected"
    UNKNOWN = "unknown"
    REVIEW_REQUIRED = "review_required"
    MONITORING = "monitoring"
    LOST = "lost"


class TrackState(str, Enum):
    """Internal lifecycle state of a tracker track.

    Distinct from high-level PersonState; tracks the association lifecycle:
    TENTATIVE -> CONFIRMED -> LOST -> REMOVED.
    """

    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    REMOVED = "removed"

    def __str__(self) -> str:
        return self.value


class ObservationType(str, Enum):
    """Whether a track's current box is from a real detection or Kalman prediction."""

    DETECTED = "detected"
    PREDICTED = "predicted"

    def __str__(self) -> str:
        return self.value


class LivenessState(str, Enum):
    """Liveness assessment outcome."""

    UNDETERMINED = "undetermined"
    LIVE = "live"
    SPOOF = "spoof"
    UNCERTAIN = "uncertain"
    ERROR = "error"

    # Aliases
    UNKNOWN = "undetermined"


class AttendanceStatus(str, Enum):
    """Final attendance decision for a student."""

    PRESENT = "present"
    ABSENT = "absent"
    UNKNOWN = "unknown"
    REVIEW_REQUIRED = "review_required"


class AttendanceMode(str, Enum):
    """Operating mode for the attendance engine."""

    QUICK = "quick"
    CONTINUOUS = "continuous"


class DeviceType(str, Enum):
    """Inference device selection."""

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"


class DetectionClass(int, Enum):
    """COCO detection class IDs used by the system."""

    PERSON = 0


class FaceQualityLevel(str, Enum):
    """Categorical face quality assessment."""

    EXCELLENT = "excellent"
    GOOD = "good"
    ACCEPTABLE = "acceptable"
    POOR = "poor"
    UNUSABLE = "unusable"

    # Backward compatibility aliases
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

    @classmethod
    def from_score(cls, score: float) -> FaceQualityLevel:
        """Map continuous quality score in [0, 1] to qualitative level."""
        if score >= 0.85:
            return cls.EXCELLENT
        elif score >= 0.70:
            return cls.GOOD
        elif score >= 0.50:
            return cls.ACCEPTABLE
        elif score >= 0.30:
            return cls.POOR
        else:
            return cls.UNUSABLE

    def __str__(self) -> str:
        return self.value


class BlurState(str, Enum):
    """Focus and sharpness evaluation state."""

    GOOD = "good"
    ACCEPTABLE = "acceptable"
    BLURRY = "blurry"
    SEVERELY_BLURRY = "severely_blurry"

    # Aliases
    SHARP = "good"
    MILD_BLUR = "blurry"
    SEVERE_BLUR = "severely_blurry"

    def __str__(self) -> str:
        return self.value


class ExposureState(str, Enum):
    """Luminance and exposure evaluation state."""

    ACCEPTABLE = "acceptable"
    TOO_DARK = "too_dark"
    TOO_BRIGHT = "too_bright"

    # Aliases
    WELL_EXPOSED = "acceptable"
    UNDEREXPOSED = "too_dark"
    OVEREXPOSED = "too_bright"
    UNEVEN_LIGHTING = "too_dark"

    def __str__(self) -> str:
        return self.value


class PoseState(str, Enum):
    """Head pose orientation state."""

    FRONTAL = "frontal"
    SLIGHTLY_ANGLED = "slightly_angled"
    ANGLED = "angled"
    EXTREME = "extreme"

    # Aliases
    SLIGHT_TURN = "slightly_angled"
    PROFILE = "angled"
    UNACCEPTABLE = "extreme"

    def __str__(self) -> str:
        return self.value


class FaceProcessingStatus(str, Enum):
    """Execution status of face processing pass for a track."""

    FACE_DETECTED = "face_detected"
    NO_FACE = "no_face"
    DETECTOR_ERROR = "detector_error"
    SKIPPED_THROTTLED = "skipped_throttled"

    # Aliases
    SUCCESS = "face_detected"
    NO_PERSONS = "no_face"
    NO_FACES = "no_face"

    def __str__(self) -> str:
        return self.value


class AttackType(str, Enum):
    """Known presentation attack categories."""

    NONE = "none"
    PRINT = "print"
    REPLAY = "replay"
    MASK_3D = "mask_3d"
    DEEPFAKE = "deepfake"
    PARTIAL = "partial"
    UNKNOWN_ATTACK = "unknown_attack"


class TemporalLivenessState(str, Enum):
    """State machine states for the Phase 6 temporal liveness decision engine.

    Models the hysteresis lifecycle of temporal evidence accumulation.
    Fail-closed: only TEMPORAL_LIVE represents a positive verification;
    all other states are safe (non-attendable) by default.
    """

    PENDING              = "pending"               # No observations yet
    COLLECTING           = "collecting"             # Accumulating observations, below min_observations
    EVALUATING           = "evaluating"             # Enough observations, computing decision
    TEMPORAL_LIVE        = "temporal_live"          # Consistent live evidence across window
    TEMPORAL_SPOOF       = "temporal_spoof"         # Consistent spoof evidence across window
    UNCERTAIN            = "uncertain"              # Ambiguous trajectory, fail-closed
    INSUFFICIENT_HISTORY = "insufficient_history"   # Not enough valid observations
    INSUFFICIENT_QUALITY = "insufficient_quality"   # Quality gate blocked all observations
    TRACK_UNSTABLE       = "track_unstable"         # Track lost/recovered recently
    PAD_CONFLICT         = "pad_conflict"           # Phase 5 and temporal disagree
    ERROR                = "error"                  # Provider failure

    def __str__(self) -> str:
        return self.value

    @property
    def is_live_positive(self) -> bool:
        """Whether this state represents a positive temporal liveness verification."""
        return self == TemporalLivenessState.TEMPORAL_LIVE

    @property
    def is_spoof_positive(self) -> bool:
        """Whether this state represents confirmed temporal spoof evidence."""
        return self in (TemporalLivenessState.TEMPORAL_SPOOF, TemporalLivenessState.PAD_CONFLICT)

    @property
    def is_terminal(self) -> bool:
        """Whether this state is a definitive security decision (not pending)."""
        return self in (
            TemporalLivenessState.TEMPORAL_LIVE,
            TemporalLivenessState.TEMPORAL_SPOOF,
            TemporalLivenessState.PAD_CONFLICT,
        )


class TrackStability(str, Enum):
    """Stability classification for a tracked person.

    Used by Phase 6 to penalize temporal evidence from unstable tracks.
    A track that frequently loses association or has just appeared cannot
    be trusted with the same weight as a long-confirmed stable track.
    """

    NEW        = "new"        # Just started, no history
    STABLE     = "stable"     # Confirmed track with consistent detections
    UNSTABLE   = "unstable"   # Recently lost or had ID switch
    RECOVERING = "recovering" # Track re-associated after brief gap

    def __str__(self) -> str:
        return self.value


class SignalName(str, Enum):
    """Identifiers for individual liveness signal providers."""

    PASSIVE_PAD = "passive_pad"
    TEMPORAL_PAD = "temporal_pad"
    MOTION = "motion"
    TEXTURE = "texture"
    HEAD_POSE = "head_pose"
    LANDMARK_STABILITY = "landmark_stability"
    SCREEN_ARTIFACT = "screen_artifact"
    ACTIVE_CHALLENGE = "active_challenge"
    DEEP_LEARNING_PAD = "deep_learning_pad"


class PadDecision(str, Enum):
    """Presentation Attack Detection outcome (Phase 5).

    PAD-specific decision semantics:
    - BONA_FIDE: Face is from a real, live person.
    - PRESENTATION_ATTACK: Face is from a spoofing instrument (photo, screen, mask).
    - UNCERTAIN: Confidence is insufficient for a binary decision (fail-closed).
    - INSUFFICIENT_QUALITY: Face quality too low for reliable PAD inference.
    - PROCESSING_ERROR: An error occurred during PAD processing.

    Maps to LivenessState for downstream consumption:
    - BONA_FIDE → LIVE
    - PRESENTATION_ATTACK → SPOOF
    - UNCERTAIN → UNCERTAIN
    - INSUFFICIENT_QUALITY → UNDETERMINED
    - PROCESSING_ERROR → ERROR
    """

    BONA_FIDE = "bona_fide"
    PRESENTATION_ATTACK = "presentation_attack"
    UNCERTAIN = "uncertain"
    INSUFFICIENT_QUALITY = "insufficient_quality"
    PROCESSING_ERROR = "processing_error"

    def to_liveness_state(self) -> "LivenessState":
        """Convert PAD decision to LivenessState for downstream compatibility."""
        _map = {
            PadDecision.BONA_FIDE: LivenessState.LIVE,
            PadDecision.PRESENTATION_ATTACK: LivenessState.SPOOF,
            PadDecision.UNCERTAIN: LivenessState.UNCERTAIN,
            PadDecision.INSUFFICIENT_QUALITY: LivenessState.UNDETERMINED,
            PadDecision.PROCESSING_ERROR: LivenessState.ERROR,
        }
        return _map[self]

    def __str__(self) -> str:
        return self.value


class DetectionSecurityState(str, Enum):
    """Per-detection security state machine states.

    Enforces the fundamental biometric security invariants:
        DETECTED != LIVE
        TRACKED != LIVE
        FACE DETECTED != STUDENT
        LIVE != ATTENDANCE

    A detection is NEVER live by default. Positive verification of bona fide liveness
    is strictly required. All other states are fail-closed (ineligible for attendance).
    """

    LIVE = "live"
    NOT_LIVE = "not_live"
    UNCERTAIN = "uncertain"
    QUALITY_INSUFFICIENT = "quality_insufficient"
    PAD_PENDING = "pad_pending"
    PAD_ERROR = "pad_error"
    NO_FACE = "no_face"

    def __str__(self) -> str:
        return self.value


class CameraHealthState(str, Enum):
    """Lifecycle states for camera devices and streams."""

    INITIALIZING = "initializing"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    STREAMING = "streaming"
    DISCONNECTED = "disconnected"
    RECONNECTING = "reconnecting"
    FAILED = "failed"
    STOPPED = "stopped"


class CaptureBackend(str, Enum):
    """Underlying video capture API backend."""

    AUTO = "auto"
    DSHOW = "dshow"
    MSMF = "msmf"
    V4L2 = "v4l2"
    FFMPEG = "ffmpeg"
    ANY = "any"


class RecognitionState(str, Enum):
    """Biometric face recognition and student identification outcome (Phase 7).

    Enforces open-set recognition principles:
    - NOT_EVALUATED: Face has not yet been processed by recognition subsystem.
    - SKIPPED: Recognition bypassed intentionally (e.g. throttled / scheduled).
    - INSUFFICIENT_QUALITY: Face quality failed minimum threshold for reliable recognition.
    - UNKNOWN: Face similarity to all enrolled gallery identities is below threshold.
    - AMBIGUOUS: Top similarity exceeds threshold, but margin between Top-1 and Top-2 is too small.
    - CANDIDATE: High-confidence match, accumulating temporal consensus.
    - IDENTIFIED: Temporally confirmed, stable identity match meeting similarity and margin thresholds.
    - STALE: Previously identified track that has not received fresh evidence within timeout.
    - SPOOF_BLOCKED: Liveness subsystem detected presentation attack or spoof; attendance ineligible.
    - ERROR: Model inference or gallery lookup error.
    """

    NOT_EVALUATED = "not_evaluated"
    SKIPPED = "skipped"
    INSUFFICIENT_QUALITY = "insufficient_quality"
    UNKNOWN = "unknown"
    AMBIGUOUS = "ambiguous"
    CANDIDATE = "candidate"
    IDENTIFIED = "identified"
    STALE = "stale"
    SPOOF_BLOCKED = "spoof_blocked"
    ERROR = "error"

    def __str__(self) -> str:
        return self.value

    @property
    def is_attendance_eligible(self) -> bool:
        """True only if identity is positively identified and not spoof-blocked."""
        return self == RecognitionState.IDENTIFIED


# ---------------------------------------------------------------------------
# Phase 8 — Evidence Fusion Types
# ---------------------------------------------------------------------------


class EvidenceOverallState(str, Enum):
    """Overall biometric decision outcome from Phase 8 Evidence Fusion.

    Strict Invariant:
    Only IDENTITY_VERIFIED has is_attendance_eligible = True.
    All other states fail closed (attendance_eligible = False).
    """

    INSUFFICIENT_EVIDENCE = "insufficient_evidence"  # Below observation or quality threshold
    UNKNOWN = "unknown"                              # Genuine human, but face unknown in gallery
    VERIFYING = "verifying"                          # High-confidence candidate accumulating temporal proof
    AMBIGUOUS = "ambiguous"                          # Twin / look-alike margin guard triggered
    IDENTITY_VERIFIED = "identity_verified"          # Positively identified + live + sufficient evidence
    SPOOF_BLOCKED = "spoof_blocked"                  # Presentation attack detected (print/screen/replay)
    CONFLICT = "conflict"                            # Unreconciled contradictory evidence between modalities
    ERROR = "error"                                  # Provider failure or exception

    def __str__(self) -> str:
        return self.value

    @property
    def is_attendance_eligible(self) -> bool:
        """Only true when all security gates pass and evidence is fully verified."""
        return self == EvidenceOverallState.IDENTITY_VERIFIED


class EvidenceReasonCode(str, Enum):
    """Structured, machine-readable reason codes explaining fusion decisions."""

    # Identity reasons
    IDENTITY_UNKNOWN = "IDENTITY_UNKNOWN"
    IDENTITY_AMBIGUOUS = "IDENTITY_AMBIGUOUS"
    IDENTITY_MARGIN_TOO_SMALL = "IDENTITY_MARGIN_TOO_SMALL"
    IDENTITY_SCORE_TOO_LOW = "IDENTITY_SCORE_TOO_LOW"
    IDENTITY_SWITCH_DETECTED = "IDENTITY_SWITCH_DETECTED"
    IDENTITY_INCONSISTENT = "IDENTITY_INCONSISTENT"

    # Quality reasons
    QUALITY_INSUFFICIENT = "QUALITY_INSUFFICIENT"
    QUALITY_STALE = "QUALITY_STALE"

    # Liveness / PAD reasons
    PAD_SPOOF_DETECTED = "PAD_SPOOF_DETECTED"
    PAD_UNCERTAIN = "PAD_UNCERTAIN"
    PAD_INSUFFICIENT = "PAD_INSUFFICIENT"
    TEMPORAL_LIVENESS_INSUFFICIENT = "TEMPORAL_LIVENESS_INSUFFICIENT"
    TEMPORAL_SPOOF_DETECTED = "TEMPORAL_SPOOF_DETECTED"

    # Tracking reasons
    TRACK_UNSTABLE = "TRACK_UNSTABLE"
    TRACK_TOO_YOUNG = "TRACK_TOO_YOUNG"
    EVIDENCE_TOO_SPARSE = "EVIDENCE_TOO_SPARSE"

    # Staleness / Missing
    STALE_RECOGNITION = "STALE_RECOGNITION"
    STALE_LIVENESS = "STALE_LIVENESS"
    MISSING_CRITICAL_EVIDENCE = "MISSING_CRITICAL_EVIDENCE"

    # Contradiction & Errors
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    MODEL_ERROR = "MODEL_ERROR"
    POLICY_REJECTED = "POLICY_REJECTED"

    # Positive confirmation
    EVIDENCE_VERIFIED = "EVIDENCE_VERIFIED"

    def __str__(self) -> str:
        return self.value


class IdentityEvidenceState(str, Enum):
    """Sub-dimension identity verification state."""

    UNKNOWN = "unknown"
    CANDIDATE = "candidate"
    VERIFIED = "verified"
    AMBIGUOUS = "ambiguous"
    UNUSABLE = "unusable"

    def __str__(self) -> str:
        return self.value


class LivenessEvidenceState(str, Enum):
    """Sub-dimension liveness verification state."""

    UNKNOWN = "unknown"
    LIVE = "live"
    SPOOF = "spoof"
    UNCERTAIN = "uncertain"
    INSUFFICIENT = "insufficient"

    def __str__(self) -> str:
        return self.value


class TrackingEvidenceState(str, Enum):
    """Sub-dimension track stability state."""

    UNSTABLE = "unstable"
    STABLE = "stable"

    def __str__(self) -> str:
        return self.value


# ---------------------------------------------------------------------------
# Phase 9 — Attendance Engine Types
# ---------------------------------------------------------------------------


class StudentAttendanceState(str, Enum):
    """Deterministic attendance lifecycle state for a student within a session."""

    SESSION_NOT_STARTED = "session_not_started"
    OBSERVED = "observed"
    CANDIDATE = "candidate"
    VERIFYING = "verifying"
    PRESENT = "present"
    TEMPORARILY_UNOBSERVED = "temporarily_unobserved"
    LEFT = "left"
    UNKNOWN = "unknown"
    AMBIGUOUS = "ambiguous"
    SPOOF_BLOCKED = "spoof_blocked"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    FINALIZED = "finalized"

    def __str__(self) -> str:
        return self.value

    @property
    def is_present(self) -> bool:
        """Only true when attendance is positively confirmed."""
        return self in (StudentAttendanceState.PRESENT, StudentAttendanceState.TEMPORARILY_UNOBSERVED)


class AttendanceSessionState(str, Enum):
    """Lifecycle state of an attendance session."""

    IDLE = "idle"
    STARTING = "starting"
    ACTIVE = "active"
    PAUSED = "paused"
    FINALIZING = "finalizing"
    FINALIZED = "finalized"

    def __str__(self) -> str:
        return self.value

    @property
    def is_active(self) -> bool:
        return self == AttendanceSessionState.ACTIVE


class AttendanceEventType(str, Enum):
    """Types of structured audit events emitted by the attendance engine."""

    SESSION_STARTED = "session_started"
    SESSION_PAUSED = "session_paused"
    SESSION_RESUMED = "session_resumed"
    SESSION_FINALIZED = "session_finalized"
    STUDENT_OBSERVED = "student_observed"
    STUDENT_CANDIDATE = "student_candidate"
    STUDENT_VERIFYING = "student_verifying"
    STUDENT_PRESENT = "student_present"
    STUDENT_TEMPORARILY_UNOBSERVED = "student_temporarily_unobserved"
    STUDENT_RETURNED = "student_returned"
    STUDENT_LEFT = "student_left"
    SPOOF_BLOCKED = "spoof_blocked"
    UNKNOWN_REJECTED = "unknown_rejected"
    AMBIGUOUS_REJECTED = "ambiguous_rejected"

    def __str__(self) -> str:
        return self.value


class AttendanceReasonCode(str, Enum):
    """Structured reason codes for attendance transitions and security vetoes."""

    EVIDENCE_SUFFICIENT = "EVIDENCE_SUFFICIENT"
    EVIDENCE_INSUFFICIENT = "EVIDENCE_INSUFFICIENT"
    TEMPORAL_DURATION_SATISFIED = "TEMPORAL_DURATION_SATISFIED"
    OBSERVATION_COUNT_SATISFIED = "OBSERVATION_COUNT_SATISFIED"
    SPOOF_ATTACK_DETECTED = "SPOOF_ATTACK_DETECTED"
    IDENTITY_UNVERIFIED = "IDENTITY_UNVERIFIED"
    IDENTITY_AMBIGUOUS = "IDENTITY_AMBIGUOUS"
    IDENTITY_UNKNOWN = "IDENTITY_UNKNOWN"
    FACE_QUALITY_DEGRADED = "FACE_QUALITY_DEGRADED"
    TEMPORARY_OCCLUSION_GRACE = "TEMPORARY_OCCLUSION_GRACE"
    DEPARTURE_TIMEOUT_EXCEEDED = "DEPARTURE_TIMEOUT_EXCEEDED"
    SESSION_WINDOW_EXPIRED = "SESSION_WINDOW_EXPIRED"
    SESSION_FINALIZED_AUTO = "SESSION_FINALIZED_AUTO"
    SESSION_FINALIZED_MANUAL = "SESSION_FINALIZED_MANUAL"
    LATE_ARRIVAL_RECORDED = "LATE_ARRIVAL_RECORDED"
    TRACK_REASSOCIATED = "TRACK_REASSOCIATED"
    DUPLICATE_OBSERVATION_IGNORED = "DUPLICATE_OBSERVATION_IGNORED"

    def __str__(self) -> str:
        return self.value



