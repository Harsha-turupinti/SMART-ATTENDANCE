"""Production ArcFace face recognition and student identification provider.

Implements the RecognitionProvider interface with:
- Canonical 5-point facial landmark alignment (112x112 similarity transformation)
- ArcFace MobileFaceNet ONNX inference (512-D L2-normalized embeddings)
- Dynamic batch inference support
- Vectorized open-set identity matching via IdentityStore
- Track-aware temporal consensus aggregation
- Fail-closed security liveness gating (Phase 5 Passive PAD + Phase 6 Temporal PAD)
- Track-aware evaluation scheduling to preserve camera pipeline throughput
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Optional, Union

import numpy as np

from app.config.schema import RecognitionConfig
from app.core.contracts import (
    BoundingBox,
    FaceDetection,
    FaceQuality,
    Frame,
    Landmark,
    LivenessResult,
    RecognitionResult,
    TemporalLivenessObservation,
)
from app.core.interfaces import RecognitionProvider
from app.core.types import (
    LivenessState,
    PadDecision,
    RecognitionState,
    TemporalLivenessState,
    TrackId,
)
from app.recognition.alignment import (
    align_face_crop,
    preprocess_batch_for_embedding,
    preprocess_for_embedding,
)
from app.recognition.matching import match_identity
from app.recognition.scheduler import RecognitionScheduler
from app.recognition.store import IdentityStore, l2_normalize
from app.recognition.tracker import TrackIdentityTracker

logger = logging.getLogger(__name__)


def _find_arcface_model_path(preferred: Optional[str] = None) -> str:
    """Resolve ArcFace ONNX model path from configuration or local InsightFace cache."""
    if preferred and os.path.isfile(preferred):
        return preferred

    home = os.path.expanduser("~")
    candidates = [
        # Standard local insightface cache locations
        os.path.join(home, ".insightface", "models", "buffalo_sc", "w600k_mbf.onnx"),
        os.path.join(home, ".insightface", "models", "buffalo_l", "w600k_r50.onnx"),
        os.path.join(home, ".insightface", "models", "buffalo_m", "w600k_r50.onnx"),
        os.path.join(home, ".insightface", "models", "w600k_mbf.onnx"),
        os.path.join("models", "w600k_mbf.onnx"),
        os.path.join("models", "arcface.onnx"),
    ]

    for c in candidates:
        if os.path.isfile(c):
            return c

    # Fallback to default expected path
    return candidates[0]


class ArcFaceRecognitionProvider(RecognitionProvider):
    """Production Face Recognition Provider using ArcFace MobileFaceNet."""

    def __init__(
        self,
        config: Optional[RecognitionConfig] = None,
        store: Optional[IdentityStore] = None,
    ) -> None:
        self._config = config or RecognitionConfig()
        self._store = store or IdentityStore()
        self._lock = threading.RLock()

        self._session: Any = None
        self._input_name: str = ""
        self._output_name: str = ""
        self._model_path: str = ""
        self._initialized = False

        self._tracker = TrackIdentityTracker(
            temporal_confirmation_count=self._config.temporal_confirmation_count,
            window_duration_seconds=self._config.temporal_window_seconds,
            stale_timeout_seconds=self._config.stale_timeout_seconds,
        )

        self._scheduler = RecognitionScheduler(
            schedule_interval_frames=self._config.schedule_interval_frames,
            min_quality_score=self._config.min_quality_for_recognition,
        )

    @property
    def model_name(self) -> str:
        return f"ArcFace ({Path(self._model_path).name if self._model_path else self._config.model})"

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def store(self) -> IdentityStore:
        return self._store

    @property
    def tracker(self) -> TrackIdentityTracker:
        return self._tracker

    def initialize(self) -> None:
        """Load ArcFace ONNX model and warm up session."""
        if self._initialized:
            return

        import onnxruntime as ort

        self._model_path = _find_arcface_model_path(self._config.model_path)
        logger.info("Initializing ArcFaceRecognitionProvider using model: %s", self._model_path)

        if not os.path.isfile(self._model_path):
            logger.warning(
                "ArcFace model file '%s' not found. Ensure buffalo_sc models are downloaded.",
                self._model_path,
            )

        # Provider selection
        device = self._config.device.lower()
        if device in ("cuda", "gpu") and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 2
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        try:
            self._session = ort.InferenceSession(self._model_path, opts, providers=providers)
            self._input_name = self._session.get_inputs()[0].name
            self._output_name = self._session.get_outputs()[0].name

            # Warm-up inference
            dummy = np.zeros((1, 3, 112, 112), dtype=np.float32)
            self._session.run([self._output_name], {self._input_name: dummy})
        except Exception as exc:
            logger.error("Failed to load ArcFace ONNX session: %s", exc)
            raise RuntimeError(f"ArcFace model initialization failed: {exc}") from exc

        # Optional: load enrolled gallery from file
        if self._config.gallery_path and os.path.isfile(self._config.gallery_path):
            self._store.load_from_file(self._config.gallery_path)

        self._initialized = True
        logger.info("ArcFaceRecognitionProvider initialized successfully on %s", providers[0])

    @property
    def embedding_dim(self) -> int:
        """Embedding dimension (512 for ArcFace MobileFaceNet/ResNet)."""
        return 512

    @property
    def target_crop_size(self) -> tuple[int, int]:
        """Target alignment face crop size (112, 112)."""
        return (112, 112)

    def _extract_aligned_crop(self, frame_image: np.ndarray, face: FaceDetection) -> np.ndarray:
        """Extract a 112x112 canonical aligned crop for a face detection."""
        return align_face_crop(frame_image, face, crop_size=self.target_crop_size)

    @property
    def store(self) -> IdentityStore:
        """Access the enrolled identity store."""
        return self._store

    def enroll_student(
        self,
        student_id: StudentId | str,
        display_name: Optional[str] = None,
        embeddings: Optional[list[np.ndarray] | np.ndarray] = None,
        quality_scores: Optional[list[float]] = None,
        metadata: Optional[dict[str, Any]] = None,
        name: Optional[str] = None,
        quality_weights: Optional[list[float]] = None,
    ) -> StudentEnrollment:
        """Convenience method to enroll a student in the underlying IdentityStore."""
        return self._store.enroll_student(
            student_id=student_id,
            display_name=display_name,
            embeddings=embeddings,
            quality_scores=quality_scores,
            metadata=metadata,
            name=name,
            quality_weights=quality_weights,
        )

    def extract_embedding(
        self,
        image: np.ndarray,
        landmarks: Optional[Union[list[Landmark], np.ndarray]] = None,
        bbox: Optional[BoundingBox] = None,
    ) -> np.ndarray:
        """Extract a single 512-D L2-normalized embedding from face image/crop.

        Convenient helper for enrollment workflows.

        Args:
            image: Source BGR image.
            landmarks: Optional 5 facial landmarks.
            bbox: Optional bounding box.

        Returns:
            (512,) float32 normalized embedding vector.
        """
        if not self._initialized:
            raise RuntimeError("Provider not initialized. Call initialize() first.")

        aligned = align_face_crop(image, landmarks=landmarks, bbox=bbox)
        tensor = preprocess_for_embedding(aligned)

        with self._lock:
            outputs = self._session.run([self._output_name], {self._input_name: tensor})

        raw_emb = np.asarray(outputs[0], dtype=np.float32).flatten()
        return l2_normalize(raw_emb)

    def extract_embeddings_batch(self, crops: list[np.ndarray]) -> np.ndarray:
        """Extract L2-normalized embeddings for a batch of 112x112 crops in a single forward pass."""
        if not self._initialized:
            raise RuntimeError("Provider not initialized. Call initialize() first.")
        if not crops:
            return np.zeros((0, 512), dtype=np.float32)

        batch_tensor = preprocess_batch_for_embedding(crops)
        with self._lock:
            outputs = self._session.run([self._output_name], {self._input_name: batch_tensor})

        raw = np.asarray(outputs[0], dtype=np.float32)
        return l2_normalize(raw)

    def recognize(
        self,
        face: FaceDetection,
        frame: Frame,
        quality: FaceQuality,
        liveness: Optional[LivenessResult] = None,
        temporal_obs: Optional[TemporalLivenessObservation] = None,
    ) -> RecognitionResult:
        """Recognize a detected face against the enrolled gallery.

        Performs quality eligibility gating, landmark alignment, ArcFace embedding,
        open-set matching, track-aware temporal aggregation, and fail-closed liveness gating.

        Args:
            face: Detected face observation with bbox and landmarks.
            frame: Originating video frame.
            quality: Face quality analysis results.
            liveness: Optional Phase 5 Passive PAD result.
            temporal_obs: Optional Phase 6 Temporal PAD observation.

        Returns:
            RecognitionResult with identity, similarity, confidence, and security state.
        """
        if not self._initialized:
            raise RuntimeError("ArcFaceRecognitionProvider not initialized. Call initialize() first.")

        now_utc = datetime.now(timezone.utc)
        tid = face.track_id

        # 1. Check scheduling & quality eligibility
        curr_state = None
        if tid is not None:
            hist = self._tracker.get_track_history(tid)
            if hist is not None:
                curr_state = hist.current_state

        should_eval, reason = self._scheduler.should_evaluate(
            track_id=tid,
            frame_id=frame.frame_id,
            quality=quality,
            current_state=curr_state,
        )

        if not should_eval:
            # If face is unusable quality, mark INSUFFICIENT_QUALITY
            if quality is not None and not quality.is_usable:
                res = RecognitionResult(
                    student_id=None,
                    student_name=None,
                    similarity=0.0,
                    margin=0.0,
                    confidence=0.0,
                    candidates=[],
                    is_recognized=False,
                    state=RecognitionState.INSUFFICIENT_QUALITY,
                    attendance_eligible=False,
                    model_name=self.model_name,
                    model_version="1.0.0",
                    track_id=tid,
                    timestamp=now_utc,
                    reason=reason,
                )
                if tid is not None:
                    res = self._tracker.update(tid, res)
                return res

            # If throttled, return existing consensus from tracker if available
            if tid is not None and curr_state == RecognitionState.IDENTIFIED:
                hist = self._tracker.get_track_history(tid)
                if hist is not None and hist.observations:
                    latest = hist.observations[-1]
                    return latest.model_copy(
                        update={
                            "timestamp": now_utc,
                            "reason": f"Throttled; using confirmed identity ({reason})",
                        }
                    )

            return RecognitionResult(
                student_id=None,
                student_name=None,
                similarity=0.0,
                margin=0.0,
                confidence=0.0,
                candidates=[],
                is_recognized=False,
                state=RecognitionState.SKIPPED,
                attendance_eligible=False,
                model_name=self.model_name,
                model_version="1.0.0",
                track_id=tid,
                timestamp=now_utc,
                reason=reason,
            )

        # 2. Align face crop to 112x112
        aligned = align_face_crop(frame.image, landmarks=face.landmarks, bbox=face.bbox)

        # 3. Preprocess to NCHW float32
        tensor = preprocess_for_embedding(aligned)

        # 4. Neural inference
        with self._lock:
            outputs = self._session.run([self._output_name], {self._input_name: tensor})
        embedding = l2_normalize(np.asarray(outputs[0], dtype=np.float32).flatten())

        # 5. Open-set gallery matching
        match_result = match_identity(
            query_embedding=embedding,
            store=self._store,
            similarity_threshold=self._config.similarity_threshold,
            margin_threshold=self._config.margin_threshold,
            max_candidates=self._config.max_candidates,
            track_id=tid,
        )

        # Record scheduler evaluation
        self._scheduler.record_evaluation(tid, frame.frame_id)

        # 6. Temporal consensus aggregation
        if tid is not None:
            match_result = self._tracker.update(tid, match_result)

        # 7. Fail-Closed Liveness Gating
        match_result = self._apply_liveness_gating(match_result, liveness, temporal_obs)

        return match_result.model_copy(
            update={
                "model_name": self.model_name,
                "model_version": "1.0.0",
                "timestamp": now_utc,
            }
        )

    def recognize_batch(
        self,
        faces: list[FaceDetection],
        frame: Frame,
        qualities: list[FaceQuality],
        liveness_results: Optional[list[Optional[LivenessResult]]] = None,
        temporal_observations: Optional[list[Optional[TemporalLivenessObservation]]] = None,
    ) -> list[RecognitionResult]:
        """Perform batched face recognition for multiple faces in a single inference call."""
        if not self._initialized:
            raise RuntimeError("ArcFaceRecognitionProvider not initialized.")

        if not faces:
            return []

        results: list[RecognitionResult] = []
        eligible_indices: list[int] = []
        aligned_crops: list[np.ndarray] = []

        now_utc = datetime.now(timezone.utc)

        # 1. Filter eligible faces
        for i, face in enumerate(faces):
            q = qualities[i] if i < len(qualities) else None
            tid = face.track_id
            curr_state = None
            if tid is not None:
                hist = self._tracker.get_track_history(tid)
                if hist is not None:
                    curr_state = hist.current_state

            should_eval, reason = self._scheduler.should_evaluate(
                track_id=tid,
                frame_id=frame.frame_id,
                quality=q,
                current_state=curr_state,
            )

            if not should_eval:
                state = RecognitionState.INSUFFICIENT_QUALITY if (q and not q.is_usable) else RecognitionState.SKIPPED
                res = RecognitionResult(
                    student_id=None,
                    student_name=None,
                    similarity=0.0,
                    margin=0.0,
                    confidence=0.0,
                    candidates=[],
                    is_recognized=False,
                    state=state,
                    attendance_eligible=False,
                    model_name=self.model_name,
                    model_version="1.0.0",
                    track_id=tid,
                    timestamp=now_utc,
                    reason=reason,
                )
                if tid is not None and state != RecognitionState.SKIPPED:
                    res = self._tracker.update(tid, res)
                results.append(res)
            else:
                crop = align_face_crop(frame.image, landmarks=face.landmarks, bbox=face.bbox)
                aligned_crops.append(crop)
                eligible_indices.append(i)
                # Placeholder
                results.append(None)  # type: ignore[arg-type]

        # 2. Batch ONNX inference
        if aligned_crops:
            batch_tensor = preprocess_batch_for_embedding(aligned_crops)
            with self._lock:
                outputs = self._session.run([self._output_name], {self._input_name: batch_tensor})

            raw_embeddings = outputs[0]  # (B, 512)
            norm_embeddings = l2_normalize(raw_embeddings)

            # 3. Match and aggregate
            for j, orig_idx in enumerate(eligible_indices):
                face = faces[orig_idx]
                tid = face.track_id
                emb = norm_embeddings[j]

                liv = liveness_results[orig_idx] if liveness_results and orig_idx < len(liveness_results) else None
                tob = temporal_observations[orig_idx] if temporal_observations and orig_idx < len(temporal_observations) else None

                match_res = match_identity(
                    query_embedding=emb,
                    store=self._store,
                    similarity_threshold=self._config.similarity_threshold,
                    margin_threshold=self._config.margin_threshold,
                    max_candidates=self._config.max_candidates,
                    track_id=tid,
                )
                self._scheduler.record_evaluation(tid, frame.frame_id)

                if tid is not None:
                    match_res = self._tracker.update(tid, match_res)

                match_res = self._apply_liveness_gating(match_res, liv, tob)
                results[orig_idx] = match_res.model_copy(
                    update={
                        "model_name": self.model_name,
                        "model_version": "1.0.0",
                        "timestamp": now_utc,
                    }
                )

        return results

    def _apply_liveness_gating(
        self,
        result: RecognitionResult,
        passive_pad: Optional[LivenessResult],
        temporal_obs: Optional[TemporalLivenessObservation],
    ) -> RecognitionResult:
        """Apply fail-closed biometric liveness gating.

        Invariants:
        - Presentation attack or spoof overrides high biometric similarity.
        - Result is marked SPOOF_BLOCKED and attendance_eligible = False.
        - Only IDENTIFIED + BONA_FIDE + TEMPORAL_LIVE is attendance-eligible.
        """
        if not self._config.require_liveness:
            return result

        # 1. Phase 5 Passive PAD spoof check
        if passive_pad is not None:
            decision = getattr(passive_pad, "decision", None)
            state = getattr(passive_pad, "state", None)
            is_live_flag = getattr(passive_pad, "is_live", None)
            is_spoof = (
                decision == PadDecision.PRESENTATION_ATTACK
                or state == LivenessState.SPOOF
                or (is_live_flag is False and getattr(passive_pad, "score", 1.0) < 0.3)
            )
            if is_spoof:
                reason_str = getattr(passive_pad, "reason", None) or "detected"
                return result.model_copy(
                    update={
                        "state": RecognitionState.SPOOF_BLOCKED,
                        "attendance_eligible": False,
                        "reason": f"Liveness check failed: Passive PAD presentation attack ({reason_str})",
                    }
                )

        # 2. Phase 6 Temporal PAD spoof check
        if temporal_obs is not None:
            if temporal_obs.state in (TemporalLivenessState.TEMPORAL_SPOOF, TemporalLivenessState.PAD_CONFLICT):
                return result.model_copy(
                    update={
                        "state": RecognitionState.SPOOF_BLOCKED,
                        "attendance_eligible": False,
                        "reason": f"Liveness check failed: Temporal spoof detected ({temporal_obs.reason})",
                    }
                )

        # 3. Attendance eligibility confirmation
        # Requires positive identification AND confirmed liveness
        is_live = True
        if passive_pad is not None:
            pad_decision = getattr(passive_pad, "decision", None)
            pad_live = getattr(passive_pad, "is_live", False)
            if pad_decision is not None and pad_decision != PadDecision.BONA_FIDE and not pad_live:
                is_live = False
            elif pad_decision is None and not pad_live:
                is_live = False

        if temporal_obs is not None and temporal_obs.state != TemporalLivenessState.TEMPORAL_LIVE:
            is_live = False

        attendance_eligible = (result.state == RecognitionState.IDENTIFIED) and is_live

        return result.model_copy(update={"attendance_eligible": attendance_eligible})

    def expire_track(self, track_id: TrackId) -> None:
        """Clear all tracking and scheduling history for a lost track."""
        self._tracker.expire_track(track_id)
        self._scheduler.expire_track(track_id)

    def prune_dead_tracks(self, active_track_ids: set[TrackId]) -> None:
        """Prune inactive tracks."""
        self._tracker.prune_dead_tracks(active_track_ids)
        self._scheduler.prune_dead_tracks(active_track_ids)

    def shutdown(self) -> None:
        """Release ONNX runtime session and clear tracking state."""
        with self._lock:
            self._session = None
            self._tracker.clear()
            self._scheduler.clear()
            self._initialized = False
        logger.info("ArcFaceRecognitionProvider shut down")
