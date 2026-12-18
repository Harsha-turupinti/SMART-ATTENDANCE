"""Phase 8 Evidence Fusion — Two-Stage Production Biometric Fusion Engine.

Implements the two-stage security decision architecture:
  Stage A: Hard Decision Safety Gates (Fail-Closed, Zero-Trust)
  Stage B: Bounded Temporal Evidence Aggregation & Consistency Consensus

Fails closed on any ambiguity, spoof attempt, or modal contradiction.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import time
from typing import Optional

from app.config.schema import EvidenceConfig
from app.core.contracts import (
    Evidence,
    FaceQuality,
    FaceQualityResult,
    Frame,
    LivenessResult,
    PersonTrack,
    RecognitionResult,
    TemporalLivenessObservation,
    Track,
)
from app.core.interfaces import EvidenceEngine
from app.core.types import (
    EvidenceOverallState,
    EvidenceReasonCode,
    FaceQualityLevel,
    IdentityEvidenceState,
    LivenessEvidenceState,
    LivenessState,
    PadDecision,
    PersonState,
    RecognitionState,
    StudentId,
    TemporalLivenessState,
    TrackId,
    TrackingEvidenceState,
    TrackState,
)
from app.evidence.aggregator import StageBAggregator
from app.evidence.gates import SafetyGates
from app.evidence.history import EvidenceHistoryManager, TrackEvidenceHistory
from app.evidence.policy import EvidenceFusionPolicy
from app.evidence.types import EvidenceSnapshot

logger = logging.getLogger(__name__)


class TwoStageEvidenceFusionEngine(EvidenceEngine):
    """Production Two-Stage Biometric Evidence Fusion Engine.

    Stage A runs non-negotiable security gates:
      1. Explicit Spoof Veto (Passive PAD + Temporal dynamics)
      2. Multi-Modal Contradiction / Conflict Check
      3. Missing / Stale Critical Evidence Guard
      4. Face Quality Floor
      5. Look-alike / Ambiguity Separation Guard
      6. Unknown Identity Rejection

    Stage B computes temporal consensus, non-linear geometric confidence,
    and applies asymmetric hysteresis across rolling observation windows.
    """

    def __init__(
        self,
        config: Optional[EvidenceConfig] = None,
        policy: Optional[EvidenceFusionPolicy] = None,
    ) -> None:
        self.policy = policy or EvidenceFusionPolicy(config)
        self.history_mgr = EvidenceHistoryManager(self.policy)
        self.safety_gates = SafetyGates(self.policy)
        self.aggregator = StageBAggregator(self.policy)
        self._is_initialized = False

    def initialize(self) -> None:
        """Initialize models, state buffers, and policy validators."""
        self.history_mgr.clear()
        self._is_initialized = True
        logger.info(
            "TwoStageEvidenceFusionEngine initialized (policy v%s, fusion v%s)",
            self.policy.policy_version,
            self.policy.fusion_version,
        )

    def shutdown(self) -> None:
        """Clean up buffers and history managers."""
        self.history_mgr.clear()
        self._is_initialized = False
        logger.info("TwoStageEvidenceFusionEngine shutdown successfully")

    def reset(self) -> None:
        """Clear all active history states."""
        self.history_mgr.clear()

    def prune_tracks(self, active_track_ids: set[TrackId], source_id: str = "default") -> int:
        """Evict stale or dead track histories."""
        return self.history_mgr.prune_dead_tracks(active_track_ids, source_id=source_id)

    def get_track_history(self, track_id: TrackId, source_id: str = "default") -> Optional[TrackEvidenceHistory]:
        """Retrieve historical observations for a track."""
        return self.history_mgr.get_or_create(track_id, source_id=source_id)

    def evaluate(
        self,
        track: Track | PersonTrack,
        recognition: Optional[RecognitionResult] = None,
        liveness: Optional[LivenessResult] = None,
        quality: Optional[FaceQuality | FaceQualityResult] = None,
        temporal: Optional[TemporalLivenessObservation] = None,
        frame: Optional[Frame] = None,
    ) -> Evidence:
        """Fuse independent multi-modal observations into an authoritative Evidence decision.

        Args:
            track: Track or PersonTrack being assessed.
            recognition: Optional Phase 7 Face Recognition observation.
            liveness: Optional Phase 5 Passive PAD observation.
            quality: Optional Phase 4 Face Quality assessment.
            temporal: Optional Phase 6 Temporal Liveness observation.
            frame: Optional video frame providing timestamp and source metadata.

        Returns:
            Authoritative, immutable Evidence contract.
        """
        t0 = time.perf_counter()
        now_mono = time.monotonic()
        now_wall = datetime.now(timezone.utc)

        tid = getattr(track, "track_id", TrackId(-1))
        source_id = getattr(frame, "source_id", "default") if frame else "default"
        frame_id = getattr(frame, "frame_id", 0) if frame else 0

        try:
            # 1. Normalize and extract incoming observations into an immutable snapshot
            snapshot = self._build_snapshot(
                track=track,
                recognition=recognition,
                liveness=liveness,
                quality=quality,
                temporal=temporal,
                frame_id=frame_id,
                now_mono=now_mono,
                now_wall=now_wall,
            )

            # 2. Update track history buffer with independence-aware downsampling
            history = self.history_mgr.get_or_create(tid, source_id=source_id)
            history.add_snapshot(snapshot, now_mono=now_mono)

            # 3. Stage A: Hard Decision Safety Gates
            gate_res = self.safety_gates.evaluate(snapshot, history, now_mono=now_mono)

            if not gate_res.passed:
                # Immediate fail-closed branch
                overall_st = gate_res.overall_state or EvidenceOverallState.INSUFFICIENT_EVIDENCE
                is_eligible = overall_st.is_attendance_eligible  # Always False for blocked gates

                # Determine sub-dimension states for reporting
                id_st = self._resolve_identity_state(snapshot)
                liv_st = self._resolve_liveness_state(snapshot)

                latency_ms = (time.perf_counter() - t0) * 1000.0
                return Evidence(
                    track_id=tid,
                    student_id=snapshot.student_id if overall_st != EvidenceOverallState.UNKNOWN else None,
                    identity_score=round(snapshot.similarity, 4),
                    liveness_score=round(snapshot.pad_score if snapshot.pad_score > 0 else snapshot.temporal_live_score, 4),
                    quality_score=round(snapshot.quality_score, 4),
                    track_stability=round(snapshot.temporal_stability, 4),
                    observation_count=history.observation_count,
                    temporal_consistency=0.0,
                    overall_score=0.0,
                    is_sufficient=False,
                    reason=gate_res.reason_text,
                    timestamp=now_wall,
                    source_id=source_id,
                    student_name=snapshot.student_name if overall_st != EvidenceOverallState.UNKNOWN else None,
                    identity_state=id_st,
                    identity_similarity=round(snapshot.similarity, 4),
                    identity_margin=round(snapshot.margin, 4),
                    identity_consistency=0.0,
                    quality_state=snapshot.quality_level,
                    passive_pad_state=snapshot.pad_state,
                    passive_pad_score=round(snapshot.pad_score, 4),
                    temporal_pad_state=snapshot.temporal_state or TemporalLivenessState.PENDING,
                    temporal_pad_score=round(snapshot.temporal_live_score, 4),
                    track_state=snapshot.track_state,
                    overall_state=overall_st,
                    attendance_eligible=False,
                    evidence_count=history.observation_count,
                    evidence_window_seconds=round(history.window_duration_seconds, 3),
                    reason_codes=gate_res.reason_codes,
                    conflict_flags=gate_res.conflict_flags,
                    is_stale=False,
                    processing_latency_ms=round(latency_ms, 3),
                    policy_version=self.policy.policy_version,
                    fusion_version=self.policy.fusion_version,
                )

            # 4. Stage B: Multi-Modal Temporal Aggregation
            agg_res = self.aggregator.aggregate(snapshot, history, now_mono=now_mono)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            return Evidence(
                track_id=tid,
                student_id=agg_res.student_id,
                identity_score=round(agg_res.identity_similarity, 4),
                liveness_score=round(agg_res.passive_pad_score if agg_res.passive_pad_score > 0 else agg_res.temporal_pad_score, 4),
                quality_score=round(agg_res.quality_score, 4),
                track_stability=round(agg_res.track_stability, 4),
                observation_count=agg_res.evidence_count,
                temporal_consistency=round(agg_res.identity_consistency, 4),
                overall_score=round(agg_res.overall_confidence, 4),
                is_sufficient=agg_res.attendance_eligible,
                reason=agg_res.reason_text,
                timestamp=now_wall,
                source_id=source_id,
                student_name=agg_res.student_name,
                identity_state=agg_res.identity_state,
                identity_similarity=round(agg_res.identity_similarity, 4),
                identity_margin=round(agg_res.identity_margin, 4),
                identity_consistency=round(agg_res.identity_consistency, 4),
                quality_state=agg_res.quality_state,
                passive_pad_state=agg_res.passive_pad_state,
                passive_pad_score=round(agg_res.passive_pad_score, 4),
                temporal_pad_state=agg_res.temporal_pad_state,
                temporal_pad_score=round(agg_res.temporal_pad_score, 4),
                track_state=agg_res.track_state,
                overall_state=agg_res.overall_state,
                attendance_eligible=agg_res.attendance_eligible,
                evidence_count=agg_res.evidence_count,
                evidence_window_seconds=round(agg_res.evidence_window_seconds, 3),
                reason_codes=agg_res.reason_codes,
                conflict_flags=[],
                is_stale=False,
                processing_latency_ms=round(latency_ms, 3),
                policy_version=self.policy.policy_version,
                fusion_version=self.policy.fusion_version,
            )

        except Exception as exc:
            logger.exception("Unexpected exception in EvidenceEngine.evaluate for track %s: %s", tid, exc)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return Evidence(
                track_id=tid,
                student_id=None,
                overall_score=0.0,
                is_sufficient=False,
                reason=f"Evidence fusion engine error: {exc}",
                timestamp=now_wall,
                source_id=source_id,
                overall_state=EvidenceOverallState.ERROR,
                attendance_eligible=False,
                reason_codes=[EvidenceReasonCode.MODEL_ERROR],
                processing_latency_ms=round(latency_ms, 3),
                policy_version=self.policy.policy_version,
                fusion_version=self.policy.fusion_version,
            )

    def _build_snapshot(
        self,
        track: Track | PersonTrack,
        recognition: Optional[RecognitionResult],
        liveness: Optional[LivenessResult],
        quality: Optional[FaceQuality | FaceQualityResult],
        temporal: Optional[TemporalLivenessObservation],
        frame_id: int,
        now_mono: float,
        now_wall: datetime,
    ) -> EvidenceSnapshot:
        """Construct immutable EvidenceSnapshot from heterogeneous inputs."""
        # Recognition
        student_id = getattr(recognition, "student_id", None) if recognition else None
        student_name = getattr(recognition, "student_name", None) if recognition else None
        rec_state = getattr(recognition, "state", RecognitionState.NOT_EVALUATED) if recognition else RecognitionState.NOT_EVALUATED
        similarity = float(getattr(recognition, "confidence", 0.0) or 0.0) if recognition else 0.0
        margin = float(getattr(recognition, "margin", 0.0) or 0.0) if recognition else 0.0
        rec_time = getattr(recognition, "timestamp", None) if recognition else None

        # Quality
        is_usable = getattr(quality, "is_usable", True) if quality is not None else False
        q_score = float(getattr(quality, "score", 0.0) or 0.0) if quality is not None else 0.0
        q_level = getattr(quality, "level", FaceQualityLevel.GOOD if is_usable else FaceQualityLevel.POOR) if quality is not None else FaceQualityLevel.POOR

        # Passive PAD
        pad_dec = getattr(liveness, "decision", None) if liveness else None
        pad_sc = float(getattr(liveness, "score", 0.0) or 0.0) if liveness else 0.0
        pad_st = getattr(liveness, "state", None) if liveness else None
        if pad_st is None:
            if pad_dec == PadDecision.PRESENTATION_ATTACK:
                pad_st = LivenessState.SPOOF
            elif pad_dec == PadDecision.BONA_FIDE:
                pad_st = LivenessState.LIVE
            elif getattr(liveness, "is_live", None) is True:
                pad_st = LivenessState.LIVE
            elif getattr(liveness, "is_live", None) is False:
                pad_st = LivenessState.SPOOF
            else:
                pad_st = LivenessState.UNKNOWN
        pad_time = getattr(liveness, "timestamp", None) if liveness else None

        # Temporal PAD
        temp_st = getattr(temporal, "state", None) if temporal else None
        temp_live = float(getattr(temporal, "live_score", 0.0) or 0.0) if temporal else 0.0
        temp_spoof = float(getattr(temporal, "spoof_score", 0.0) or 0.0) if temporal else 0.0
        temp_stab = float(getattr(temporal, "stability", 1.0) or 1.0) if temporal else 1.0

        # Track
        track_raw_st = getattr(track, "state", None)
        if isinstance(track_raw_st, TrackState):
            track_st = track_raw_st
        elif track_raw_st == PersonState.LOST:
            track_st = TrackState.LOST
        elif track_raw_st == PersonState.NEW:
            track_st = TrackState.TENTATIVE
        else:
            track_st = TrackState.CONFIRMED
        track_age = int(getattr(track, "age", 1) or 1)

        return EvidenceSnapshot(
            monotonic_time=now_mono,
            wall_time=now_wall,
            track_id=getattr(track, "track_id", TrackId(-1)),
            frame_id=frame_id,
            student_id=student_id,
            student_name=student_name,
            recognition_state=rec_state,
            similarity=similarity,
            margin=margin,
            recognition_raw_timestamp=rec_time,
            is_usable_quality=is_usable,
            quality_score=q_score,
            quality_level=q_level,
            pad_decision=pad_dec,
            pad_score=pad_sc,
            pad_state=pad_st,
            pad_raw_timestamp=pad_time,
            temporal_state=temp_st,
            temporal_live_score=temp_live,
            temporal_spoof_score=temp_spoof,
            temporal_stability=temp_stab,
            track_state=track_st,
            track_age_frames=track_age,
        )

    def _resolve_identity_state(self, snapshot: EvidenceSnapshot) -> IdentityEvidenceState:
        """Map recognition state to IdentityEvidenceState."""
        if snapshot.recognition_state == RecognitionState.IDENTIFIED:
            return IdentityEvidenceState.VERIFIED
        if snapshot.recognition_state == RecognitionState.CANDIDATE:
            return IdentityEvidenceState.CANDIDATE
        if snapshot.recognition_state == RecognitionState.AMBIGUOUS:
            return IdentityEvidenceState.AMBIGUOUS
        if snapshot.recognition_state == RecognitionState.INSUFFICIENT_QUALITY:
            return IdentityEvidenceState.UNUSABLE
        return IdentityEvidenceState.UNKNOWN

    def _resolve_liveness_state(self, snapshot: EvidenceSnapshot) -> LivenessEvidenceState:
        """Map PAD/temporal state to LivenessEvidenceState."""
        if (
            snapshot.pad_decision == PadDecision.PRESENTATION_ATTACK
            or snapshot.pad_state == LivenessState.SPOOF
            or snapshot.temporal_state == TemporalLivenessState.TEMPORAL_SPOOF
        ):
            return LivenessEvidenceState.SPOOF
        if (
            snapshot.pad_decision == PadDecision.BONA_FIDE
            or snapshot.temporal_state == TemporalLivenessState.TEMPORAL_LIVE
        ):
            return LivenessEvidenceState.LIVE
        if snapshot.temporal_state in (
            TemporalLivenessState.COLLECTING,
            TemporalLivenessState.EVALUATING,
            TemporalLivenessState.PENDING,
        ):
            return LivenessEvidenceState.UNCERTAIN
        return LivenessEvidenceState.INSUFFICIENT
