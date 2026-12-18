"""Phase 8 Evidence Fusion — Types, States, and Internal Snapshot Models.

Defines inter-module contracts, sub-dimension states, structured reason codes,
and bounded evidence snapshot structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from app.core.contracts import (
    FaceQuality,
    FaceQualityResult,
    LivenessResult,
    RecognitionResult,
    TemporalLivenessObservation,
    Track,
)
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
    TrackId,
    TrackingEvidenceState,
    TrackState,
)


@dataclass(frozen=True)
class EvidenceSnapshot:
    """Immutable, timestamped observation snapshot for a single vision track."""

    monotonic_time: float
    wall_time: datetime
    track_id: TrackId
    frame_id: int = 0

    # Recognition observation
    student_id: Optional[StudentId] = None
    student_name: Optional[str] = None
    recognition_state: RecognitionState = RecognitionState.NOT_EVALUATED
    similarity: float = 0.0
    margin: float = 0.0
    recognition_raw_timestamp: Optional[datetime] = None

    # Face Quality observation
    is_usable_quality: bool = True
    quality_score: float = 0.8
    quality_level: FaceQualityLevel = FaceQualityLevel.GOOD

    # Passive PAD observation (Phase 5)
    pad_decision: Optional[PadDecision] = None
    pad_score: float = 0.0
    pad_state: LivenessState = LivenessState.UNKNOWN
    pad_raw_timestamp: Optional[datetime] = None

    # Temporal PAD observation (Phase 6)
    temporal_state: Optional[TemporalLivenessState] = None
    temporal_live_score: float = 0.0
    temporal_spoof_score: float = 0.0
    temporal_stability: float = 1.0

    # Tracking observation
    track_state: TrackState = TrackState.CONFIRMED
    track_age_frames: int = 1


__all__ = [
    "EvidenceOverallState",
    "EvidenceReasonCode",
    "EvidenceSnapshot",
    "IdentityEvidenceState",
    "LivenessEvidenceState",
    "TrackingEvidenceState",
]
