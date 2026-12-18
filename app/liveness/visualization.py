"""Liveness / PAD real-time visual observability overlay.

Renders security-critical Presentation Attack Detection (PAD) status cards
directly beside detected faces and tracks:
- LIVE / BONA_FIDE (Bright Green)
- NOT LIVE / SPOOF (Prominent Red with attack type and score)
- UNCERTAIN (Yellow)
- QUALITY INSUFFICIENT (Orange, when gated by Phase 4 quality)
- PAD ERROR (Crimson, when inference fails)
- PAD: ANALYZING... (Slate, when PAD is pending or observation is stale)

Guarantees per-track multi-person isolation without cross-track contamination.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import threading
import time
from typing import Any, Optional, Union

import cv2
import numpy as np

from app.core.contracts import (
    BoundingBox,
    DetectionSecurityStatus,
    FaceDetection,
    FaceObservation,
    LivenessResult,
    TemporalLivenessObservation,
    Track,
)
from app.core.types import (
    AttackType,
    DetectionSecurityState,
    LivenessState,
    PadDecision,
    SignalName,
    TemporalLivenessState,
    TrackId,
)
from app.liveness.crop import extract_scaled_face_crop, get_scaled_crop_bbox

logger = logging.getLogger(__name__)

# BGR Color Palette
COLOR_LIVE = (0, 200, 0)          # Green
COLOR_SPOOF = (0, 0, 230)         # Bright/Bold Red
COLOR_UNCERTAIN = (0, 215, 255)   # Gold / Yellow
COLOR_QUALITY = (0, 140, 255)     # Orange
COLOR_ERROR = (180, 0, 180)       # Crimson / Purple
COLOR_PENDING = (180, 180, 180)   # Slate / Light Gray
COLOR_STALE = (120, 120, 120)     # Muted Gray
COLOR_NO_FACE = (140, 140, 140)   # Gray for person detections without face
COLOR_BG = (20, 20, 20)           # Dark Card Background
COLOR_TEXT_MAIN = (255, 255, 255) # White
COLOR_TEXT_SUB = (210, 210, 210)  # Light Gray


@dataclass
class _CachedResult:
    """Internal cache entry for per-track liveness results."""
    result: LivenessResult
    cached_mono: float
    quality: Optional[Any] = None
    temporal_obs: Optional[TemporalLivenessObservation] = None


@dataclass
class PadVisualStatus:
    """Resolved human-readable visual display status for a track/face."""
    decision: PadDecision
    status_text: str
    live_score: Optional[float]
    spoof_score: Optional[float]
    attack_type: AttackType
    quality_level: Optional[str]
    quality_score: Optional[float]
    reason: str
    is_stale: bool
    is_pending: bool
    color: tuple[int, int, int]
    security_state: DetectionSecurityState = DetectionSecurityState.PAD_PENDING
    face_size: Optional[tuple[int, int]] = None
    blur_val: Optional[float] = None
    brightness_val: Optional[float] = None
    pose_yaw: Optional[float] = None
    pose_pitch: Optional[float] = None
    detector_confidence: Optional[float] = None
    flags: list[str] = field(default_factory=list)
    model_info: Optional[str] = None
    raw_logits: Optional[list[float]] = None
    # Phase 6 Temporal Fields
    temporal_state: Optional[TemporalLivenessState] = None
    temporal_live_score: Optional[float] = None
    temporal_spoof_score: Optional[float] = None
    temporal_window_s: Optional[float] = None
    temporal_obs_count: Optional[int] = None
    temporal_motion_px: Optional[float] = None
    temporal_pose_std: Optional[float] = None
    temporal_pad_consistency: Optional[float] = None
    temporal_reason: Optional[str] = None


class LivenessVisualizer:
    """Overlays real-time liveness / PAD status cards beside existing detections.

    Usage::

        viz = LivenessVisualizer(mode="detailed", position="beside")
        annotated = viz.render(
            frame_image,
            faces=result.faces,
            liveness_results=result.liveness_results,
            qualities=result.qualities,
            tracks=result.tracks,
        )
    """

    def __init__(
        self,
        config: Optional[Any] = None,
        mode: str = "detailed",
        show_confidence: bool = True,
        show_attack_type: bool = True,
        show_scores: bool = True,
        show_quality: bool = True,
        position: str = "beside",
        ttl_seconds: float = 3.0,
        highlight_spoof_box: bool = True,
        show_pending: bool = True,
        show_unfaced_tracks: bool = False,
        show_pad_debug_crop: bool = False,
    ) -> None:
        """Initialize the liveness visualizer.

        Args:
            config: Optional VisualizationConfig schema instance.
            mode: Display detail level ('simple' or 'detailed').
            show_confidence: Whether to display score values.
            show_attack_type: Whether to display attack label (print/replay) on spoofs.
            show_scores: Whether to display both live and spoof scores.
            show_quality: Whether to show face quality state in the card.
            position: Card placement ('beside', 'top', or 'auto').
            ttl_seconds: Max seconds to display a cached decision before showing ANALYZING.
            highlight_spoof_box: Whether to draw a bold red border on spoofed faces.
            show_pending: Whether to render 'PAD PENDING' when no result exists yet.
            show_unfaced_tracks: Whether to render 'NO FACE' cards for tracks lacking a face.
            show_pad_debug_crop: Whether to render picture-in-picture PAD input crop.
        """
        if config is not None:
            self._mode = getattr(config, "pad_info_level", mode)
            self._show_confidence = getattr(config, "show_pad_scores", show_confidence)
            self._show_attack_type = True
            self._show_scores = getattr(config, "show_pad_scores", show_scores)
            self._show_quality = getattr(config, "show_face_quality", show_quality)
            self._position = getattr(config, "pad_position", position)
            self._ttl_seconds = float(getattr(config, "pad_ttl_seconds", ttl_seconds))
            self._highlight_spoof_box = getattr(config, "highlight_spoof_box", highlight_spoof_box)
            self._show_pending = getattr(config, "show_pending", show_pending)
            self._show_unfaced_tracks = getattr(config, "show_unfaced_tracks", show_unfaced_tracks)
            self._show_pad_debug_crop = getattr(config, "show_pad_debug_crop", show_pad_debug_crop)
        else:
            self._mode = mode
            self._show_confidence = show_confidence
            self._show_attack_type = show_attack_type
            self._show_scores = show_scores
            self._show_quality = show_quality
            self._position = position
            self._ttl_seconds = ttl_seconds
            self._highlight_spoof_box = highlight_spoof_box
            self._show_pending = show_pending
            self._show_unfaced_tracks = show_unfaced_tracks
            self._show_pad_debug_crop = show_pad_debug_crop

        self._lock = threading.Lock()
        self._cache: dict[TrackId, _CachedResult] = {}
        self._last_prune_mono = time.monotonic()

    @property
    def mode(self) -> str:
        return self._mode

    @mode.setter
    def mode(self, val: str) -> None:
        self._mode = val

    @property
    def show_pad_debug_crop(self) -> bool:
        return self._show_pad_debug_crop

    @show_pad_debug_crop.setter
    def show_pad_debug_crop(self, val: bool) -> None:
        self._show_pad_debug_crop = val

    def clear_cache(self) -> None:
        """Clear all cached per-track liveness decisions."""
        with self._lock:
            self._cache.clear()

    def resolve_security_status(
        self,
        track_id: TrackId,
        face: Optional[Any] = None,
        quality: Optional[Any] = None,
        fresh_result: Optional[LivenessResult] = None,
        source_id: str = "default",
        frame_id: int = 0,
        timestamp: Optional[datetime] = None,
        now: Optional[float] = None,
        has_face: Optional[bool] = None,
        temporal_obs: Optional[TemporalLivenessObservation] = None,
    ) -> DetectionSecurityStatus:
        """Resolve strongly typed DetectionSecurityStatus under strict fail-closed security rules.

        Invariants enforced:
            DETECTED != LIVE
            TRACKED != LIVE
            FACE DETECTED != STUDENT
            LIVE != ATTENDANCE

        Under NO circumstances will NO_FACE, QUALITY_INSUFFICIENT, PAD_PENDING,
        PAD_ERROR, or UNCERTAIN be evaluated as LIVE.
        """
        if now is None:
            now = time.monotonic()
        if timestamp is None:
            timestamp = datetime.now(timezone.utc)

        # Determine face presence
        face_present = has_face if has_face is not None else (face is not None)

        if not face_present:
            return DetectionSecurityStatus(
                source_id=source_id,
                track_id=track_id,
                frame_id=frame_id,
                timestamp=timestamp,
                person_detected=True,
                face_detected=False,
                face_quality_status=None,
                pad_status=None,
                live_score=None,
                spoof_score=None,
                uncertainty_score=None,
                security_state=DetectionSecurityState.NO_FACE,
                reason="No face detected in person track",
            )

        # Check quality gating
        quality_usable = getattr(quality, "is_usable", True) if quality is not None else True
        q_level = getattr(quality, "level", None)
        q_level_str = (
            q_level.value.upper()
            if q_level is not None and hasattr(q_level, "value")
            else (str(q_level) if q_level else None)
        )
        if not quality_usable:
            reason = "Quality insufficient for PAD analysis"
            if quality is not None:
                flags = getattr(quality, "flags", [])
                if flags:
                    reason = ", ".join(f.replace("_", " ").title() for f in flags[:2])
            return DetectionSecurityStatus(
                source_id=source_id,
                track_id=track_id,
                frame_id=frame_id,
                timestamp=timestamp,
                person_detected=True,
                face_detected=True,
                face_quality_status=q_level_str or "UNUSABLE",
                pad_status=PadDecision.INSUFFICIENT_QUALITY,
                live_score=0.0,
                spoof_score=0.0,
                uncertainty_score=1.0,
                security_state=DetectionSecurityState.QUALITY_INSUFFICIENT,
                reason=reason,
            )

        # Check for fresh or cached PAD result
        target_res = fresh_result
        is_stale = False
        if target_res is None and track_id is not None:
            with self._lock:
                cached = self._cache.get(track_id)
                if cached is not None:
                    target_res = cached.result
                    if (now - cached.cached_mono) > self._ttl_seconds:
                        is_stale = True

        if is_stale:
            return DetectionSecurityStatus(
                source_id=source_id,
                track_id=track_id,
                frame_id=frame_id,
                timestamp=timestamp,
                person_detected=True,
                face_detected=True,
                face_quality_status=q_level_str,
                pad_status=None,
                live_score=None,
                spoof_score=None,
                uncertainty_score=None,
                security_state=DetectionSecurityState.PAD_PENDING,
                reason="Stale PAD result expired",
            )

        if target_res is None:
            return DetectionSecurityStatus(
                source_id=source_id,
                track_id=track_id,
                frame_id=frame_id,
                timestamp=timestamp,
                person_detected=True,
                face_detected=True,
                face_quality_status=q_level_str,
                pad_status=None,
                live_score=None,
                spoof_score=None,
                uncertainty_score=None,
                security_state=DetectionSecurityState.PAD_PENDING,
                reason="PAD evaluation pending",
            )

        # Map from resolved Phase 5 PAD decision
        dec = target_res.decision
        if dec is None:
            if target_res.state == LivenessState.LIVE:
                dec = PadDecision.BONA_FIDE
            elif target_res.state == LivenessState.SPOOF:
                dec = PadDecision.PRESENTATION_ATTACK
            elif target_res.state == LivenessState.ERROR:
                dec = PadDecision.PROCESSING_ERROR
            else:
                dec = PadDecision.UNCERTAIN

        live_score = float(target_res.score)
        spoof_score = round(max(0.0, min(1.0, 1.0 - live_score)), 2)
        unc_score = round(1.0 - abs(live_score - 0.5) * 2.0, 2)

        if dec == PadDecision.BONA_FIDE:
            if temporal_obs is not None:
                if temporal_obs.state in (TemporalLivenessState.TEMPORAL_SPOOF, TemporalLivenessState.PAD_CONFLICT):
                    sec_state = DetectionSecurityState.NOT_LIVE
                    reason = f"Temporal spoof detected ({temporal_obs.reason})"
                elif temporal_obs.state == TemporalLivenessState.TEMPORAL_LIVE:
                    sec_state = DetectionSecurityState.LIVE
                    reason = "Live face verified (passive + temporal confirmed)"
                elif temporal_obs.state in (
                    TemporalLivenessState.COLLECTING,
                    TemporalLivenessState.PENDING,
                    TemporalLivenessState.EVALUATING,
                    TemporalLivenessState.INSUFFICIENT_HISTORY,
                ):
                    sec_state = DetectionSecurityState.PAD_PENDING
                    reason = f"Temporal evidence accumulating ({temporal_obs.observation_count} obs)"
                else:
                    sec_state = DetectionSecurityState.UNCERTAIN
                    reason = f"Temporal evidence uncertain ({temporal_obs.reason})"
            else:
                sec_state = DetectionSecurityState.LIVE
                reason = "Live face verified"
        elif dec == PadDecision.PRESENTATION_ATTACK:
            sec_state = DetectionSecurityState.NOT_LIVE
            reason = target_res.reason or "Presentation attack detected"
        elif dec == PadDecision.PROCESSING_ERROR:
            sec_state = DetectionSecurityState.PAD_ERROR
            reason = target_res.reason or "PAD processing error"
        elif dec == PadDecision.INSUFFICIENT_QUALITY:
            sec_state = DetectionSecurityState.QUALITY_INSUFFICIENT
            reason = target_res.reason or "Quality insufficient"
        else:
            sec_state = DetectionSecurityState.UNCERTAIN
            reason = target_res.reason or "Inconclusive liveness signals"

        return DetectionSecurityStatus(
            source_id=source_id,
            track_id=track_id,
            frame_id=frame_id,
            timestamp=timestamp,
            person_detected=True,
            face_detected=True,
            face_quality_status=q_level_str,
            pad_status=dec,
            live_score=live_score,
            spoof_score=spoof_score,
            uncertainty_score=unc_score,
            security_state=sec_state,
            reason=reason,
        )

    def render(
        self,
        image: np.ndarray,
        faces: Optional[Union[list[FaceDetection], list[FaceObservation], list[tuple[int, int, int, int]]]] = None,
        liveness_results: Optional[Union[list[Optional[LivenessResult]], dict[TrackId, LivenessResult]]] = None,
        qualities: Optional[list[Any]] = None,
        tracks: Optional[list[Track]] = None,
        face_bboxes: Optional[list[tuple[int, int, int, int]]] = None,
        show_unfaced_tracks: Optional[bool] = None,
        now: Optional[float] = None,
        temporal_observations: Optional[Union[list[TemporalLivenessObservation], dict[TrackId, TemporalLivenessObservation]]] = None,
    ) -> np.ndarray:
        """Render PAD status cards on the image beside detected faces.

        Supports both modern (faces=..., liveness_results=...) and legacy
        (face_bboxes=..., liveness_results=...) signatures.

        Args:
            image: BGR frame array.
            faces: Detected faces in frame.
            liveness_results: LivenessResult items from current frame cycle.
            qualities: Corresponding face quality results.
            tracks: Active person tracks for association and cache pruning.
            face_bboxes: Legacy list of (x1, y1, x2, y2) bounding boxes.
            show_unfaced_tracks: Whether to render NO FACE cards for tracks without faces.
            now: Monotonic timestamp for deterministic cache TTL expiration.
            temporal_observations: Phase 6 TemporalLivenessObservation items.

        Returns:
            Annotated BGR image.
        """
        if image is None or image.size == 0:
            return image if image is not None else np.zeros((1, 1, 3), dtype=np.uint8)

        # 1. Normalize input face items
        raw_faces = faces if faces is not None else face_bboxes
        if (raw_faces is None or len(raw_faces) == 0) and not (show_unfaced_tracks and tracks):
            return image

        if now is None:
            now = time.monotonic()

        # Parse temporal observations
        temporal_map: dict[Optional[TrackId], TemporalLivenessObservation] = {}
        if temporal_observations is not None:
            if isinstance(temporal_observations, dict):
                for tid, tobs in temporal_observations.items():
                    if tobs is not None:
                        temporal_map[tid] = tobs
            else:
                for tobs in temporal_observations:
                    if tobs is not None:
                        temporal_map[tobs.track_id] = tobs

        # 2. Ingest fresh liveness results into cache
        fresh_map: dict[Optional[TrackId], LivenessResult] = {}
        if liveness_results is not None:
            if isinstance(liveness_results, dict):
                for tid, res in liveness_results.items():
                    if res is not None:
                        fresh_map[tid] = res
                        t_entry = temporal_map.get(tid)
                        with self._lock:
                            self._cache[tid] = _CachedResult(result=res, cached_mono=now, temporal_obs=t_entry)
            else:
                for res in liveness_results:
                    if res is not None:
                        fresh_map[res.track_id] = res
                        if res.track_id is not None:
                            t_entry = temporal_map.get(res.track_id)
                            with self._lock:
                                self._cache[res.track_id] = _CachedResult(result=res, cached_mono=now, temporal_obs=t_entry)

        # 3. Periodically prune dead tracks from cache
        if tracks is not None and (now - self._last_prune_mono) > 5.0:
            self._prune_cache(tracks, now)

        # 4. Render status card for each face
        processed_track_ids: set[TrackId] = set()
        if raw_faces is not None:
            for idx, item in enumerate(raw_faces):
                bbox, track_id = self._extract_bbox_and_track_id(item)
                if bbox is None:
                    continue
                if track_id is not None:
                    processed_track_ids.add(track_id)

                quality = None
                if qualities is not None and idx < len(qualities):
                    quality = qualities[idx]
                elif hasattr(item, "quality"):
                    quality = getattr(item, "quality")

                # Look up fresh or cached PAD result and temporal observation
                conf = getattr(item, "confidence", None) or getattr(item, "detection_confidence", None)
                res = fresh_map.get(track_id)
                t_obs = temporal_map.get(track_id)
                status = self._resolve_status(
                    track_id, res, quality, now, has_face=True, bbox=bbox, confidence=conf, temporal_obs=t_obs
                )

                if status.is_pending and not self._show_pending:
                    continue

                # Draw the PAD status overlay
                self._draw_pad_card(image, bbox, track_id, status)

        # 5. Optional: Render NO FACE status for tracks without faces
        show_unfaced = show_unfaced_tracks if show_unfaced_tracks is not None else self._show_unfaced_tracks
        if show_unfaced and tracks is not None:
            for trk in tracks:
                tid = getattr(trk, "track_id", None)
                if tid is not None and tid not in processed_track_ids:
                    t_bbox = getattr(trk, "bbox", None)
                    if t_bbox is not None:
                        tb = (int(t_bbox.x1), int(t_bbox.y1), int(t_bbox.x2), int(t_bbox.y2))
                        status = self._resolve_status(tid, None, None, now, has_face=False)
                        self._draw_pad_card(image, tb, tid, status)

        # 6. Optional: Render Picture-in-Picture PAD debug crop if enabled
        if self._show_pad_debug_crop and raw_faces:
            self._draw_debug_pip(image, raw_faces[0])

        return image

    def _extract_bbox_and_track_id(
        self,
        item: Any,
    ) -> tuple[Optional[tuple[int, int, int, int]], Optional[TrackId]]:
        """Extract (x1, y1, x2, y2) and optional track_id from face input."""
        if isinstance(item, tuple) and len(item) == 4:
            return (int(item[0]), int(item[1]), int(item[2]), int(item[3])), None

        if hasattr(item, "face_bbox"):
            b = item.face_bbox
            tid = getattr(item, "track_id", None)
            return (int(b.x1), int(b.y1), int(b.x2), int(b.y2)), tid

        if hasattr(item, "bbox"):
            b = item.bbox
            tid = getattr(item, "track_id", None)
            return (int(b.x1), int(b.y1), int(b.x2), int(b.y2)), tid

        return None, None

    def _resolve_status(
        self,
        track_id: Optional[TrackId],
        fresh_result: Optional[LivenessResult],
        quality: Optional[Any],
        now: float,
        has_face: bool = True,
        bbox: Optional[tuple[int, int, int, int]] = None,
        confidence: Optional[float] = None,
        temporal_obs: Optional[TemporalLivenessObservation] = None,
    ) -> PadVisualStatus:
        """Resolve the visual status for a track/face under Phase 5 & 6 invariants."""
        q_level = getattr(quality, "level", None)
        q_level_str = q_level.value.upper() if q_level is not None and hasattr(q_level, "value") else (str(q_level) if q_level else None)
        q_score = getattr(quality, "score", None) or getattr(quality, "overall_score", None)

        face_w = (bbox[2] - bbox[0]) if bbox is not None else None
        face_h = (bbox[3] - bbox[1]) if bbox is not None else None
        face_size = (face_w, face_h) if (face_w is not None and face_h is not None) else None

        blur_val = getattr(quality, "sharpness", None)
        brightness_val = getattr(quality, "brightness", None)
        pose_yaw = getattr(quality, "yaw", None)
        pose_pitch = getattr(quality, "pitch", None)
        flags = getattr(quality, "flags", [])
        det_conf = confidence
        if det_conf is None and hasattr(quality, "confidence"):
            det_conf = getattr(quality, "confidence")

        target_res = fresh_result
        is_stale = False
        cached_mono = now

        # If no fresh result in this cycle, check track cache
        if track_id is not None:
            with self._lock:
                cached = self._cache.get(track_id)
                if cached is not None:
                    if target_res is None:
                        target_res = cached.result
                        cached_mono = cached.cached_mono
                        if (now - cached_mono) > self._ttl_seconds:
                            is_stale = True
                    if temporal_obs is None:
                        temporal_obs = cached.temporal_obs

        t_state = temporal_obs.state if temporal_obs else None
        t_live = temporal_obs.temporal_live_score if temporal_obs else None
        t_spoof = temporal_obs.temporal_spoof_score if temporal_obs else None
        t_win = temporal_obs.window_duration_s if temporal_obs else None
        t_obs = temporal_obs.observation_count if temporal_obs else None
        t_mot = temporal_obs.bbox_motion_mean_px if temporal_obs else None
        t_pose = round((temporal_obs.pose_variation_yaw + temporal_obs.pose_variation_pitch) / 2.0, 1) if temporal_obs else None
        t_pad = temporal_obs.passive_pad_score_mean if temporal_obs else None
        t_reason = temporal_obs.reason if temporal_obs else None

        if not has_face:
            return PadVisualStatus(
                decision=PadDecision.UNCERTAIN,
                status_text="NO FACE",
                live_score=None,
                spoof_score=None,
                attack_type=AttackType.NONE,
                quality_level=None,
                quality_score=None,
                reason="No face detected in person track",
                is_stale=False,
                is_pending=True,
                color=COLOR_NO_FACE,
                security_state=DetectionSecurityState.NO_FACE,
                face_size=None,
                blur_val=None,
                brightness_val=None,
                pose_yaw=None,
                pose_pitch=None,
                detector_confidence=None,
                flags=[],
                temporal_state=t_state,
                temporal_live_score=t_live,
                temporal_spoof_score=t_spoof,
                temporal_window_s=t_win,
                temporal_obs_count=t_obs,
                temporal_motion_px=t_mot,
                temporal_pose_std=t_pose,
                temporal_pad_consistency=t_pad,
                temporal_reason=t_reason,
            )

        # Check if quality gating immediately declares insufficient quality
        quality_usable = getattr(quality, "is_usable", True) if quality is not None else True

        # Extract model info and raw logits from PAD target_res if available
        model_info: Optional[str] = None
        raw_logits: Optional[list[float]] = None
        if target_res is not None:
            if target_res.model_name:
                model_info = target_res.model_name
                if target_res.model_version:
                    model_info += f" v{target_res.model_version}"
            if target_res.signals:
                for s in target_res.signals:
                    if s.signal_name == SignalName.PASSIVE_PAD and s.metadata:
                        if "raw_logits" in s.metadata and s.metadata["raw_logits"]:
                            raw_logits = s.metadata["raw_logits"]
                        if "model_name" in s.metadata:
                            model_info = s.metadata["model_name"]
                            if "model_version" in s.metadata:
                                model_info += f" v{s.metadata['model_version']}"
                        break

        # Case 1: Quality gating rejects face before / during PAD
        if not quality_usable or (target_res is not None and target_res.decision == PadDecision.INSUFFICIENT_QUALITY):
            reason = "Quality insufficient"
            if flags:
                reason = ", ".join(f.replace("_", " ").title() for f in flags[:2])
            elif getattr(quality, "sharpness", 100.0) < 50.0:
                reason = f"Low sharpness ({getattr(quality, 'sharpness', 0):.0f})"
            elif abs(getattr(quality, "yaw", 0.0)) > 25.0:
                reason = f"Extreme yaw ({getattr(quality, 'yaw', 0):.0f}°)"
            elif abs(getattr(quality, "pitch", 0.0)) > 20.0:
                reason = f"Extreme pitch ({getattr(quality, 'pitch', 0):.0f}°)"

            return PadVisualStatus(
                decision=PadDecision.INSUFFICIENT_QUALITY,
                status_text="QUALITY INSUFFICIENT",
                live_score=0.0,
                spoof_score=0.0,
                attack_type=AttackType.NONE,
                quality_level=q_level_str or "UNUSABLE",
                quality_score=q_score,
                reason=reason,
                is_stale=False,
                is_pending=False,
                color=COLOR_QUALITY,
                security_state=DetectionSecurityState.QUALITY_INSUFFICIENT,
                face_size=face_size,
                blur_val=blur_val,
                brightness_val=brightness_val,
                pose_yaw=pose_yaw,
                pose_pitch=pose_pitch,
                detector_confidence=det_conf,
                flags=flags,
                model_info=model_info,
                raw_logits=raw_logits,
                temporal_state=t_state,
                temporal_live_score=t_live,
                temporal_spoof_score=t_spoof,
                temporal_window_s=t_win,
                temporal_obs_count=t_obs,
                temporal_motion_px=t_mot,
                temporal_pose_std=t_pose,
                temporal_pad_consistency=t_pad,
                temporal_reason=t_reason,
            )

        # Case 2: Stale result (> TTL)
        if is_stale:
            return PadVisualStatus(
                decision=PadDecision.UNCERTAIN,
                status_text="PAD PENDING",
                live_score=None,
                spoof_score=None,
                attack_type=AttackType.NONE,
                quality_level=q_level_str,
                quality_score=q_score,
                reason="Stale PAD result",
                is_stale=True,
                is_pending=True,
                color=COLOR_STALE,
                security_state=DetectionSecurityState.PAD_PENDING,
                face_size=face_size,
                blur_val=blur_val,
                brightness_val=brightness_val,
                pose_yaw=pose_yaw,
                pose_pitch=pose_pitch,
                detector_confidence=det_conf,
                flags=flags,
                model_info=model_info,
                raw_logits=raw_logits,
                temporal_state=t_state,
                temporal_live_score=t_live,
                temporal_spoof_score=t_spoof,
                temporal_window_s=t_win,
                temporal_obs_count=t_obs,
                temporal_motion_px=t_mot,
                temporal_pose_std=t_pose,
                temporal_pad_consistency=t_pad,
                temporal_reason=t_reason,
            )

        # Case 3: Pending result (PAD has not yet run on this track)
        if target_res is None:
            return PadVisualStatus(
                decision=PadDecision.UNCERTAIN,
                status_text="PAD PENDING",
                live_score=None,
                spoof_score=None,
                attack_type=AttackType.NONE,
                quality_level=q_level_str,
                quality_score=q_score,
                reason="PAD evaluation in progress",
                is_stale=False,
                is_pending=True,
                color=COLOR_PENDING,
                security_state=DetectionSecurityState.PAD_PENDING,
                face_size=face_size,
                blur_val=blur_val,
                brightness_val=brightness_val,
                pose_yaw=pose_yaw,
                pose_pitch=pose_pitch,
                detector_confidence=det_conf,
                flags=flags,
                model_info=model_info,
                raw_logits=raw_logits,
                temporal_state=t_state,
                temporal_live_score=t_live,
                temporal_spoof_score=t_spoof,
                temporal_window_s=t_win,
                temporal_obs_count=t_obs,
                temporal_motion_px=t_mot,
                temporal_pose_std=t_pose,
                temporal_pad_consistency=t_pad,
                temporal_reason=t_reason,
            )

        # Case 4: Resolved PAD decision from Phase 5 model/aggregator
        dec = target_res.decision
        if dec is None:
            # Fallback mapping from LivenessState
            if target_res.state == LivenessState.LIVE:
                dec = PadDecision.BONA_FIDE
            elif target_res.state == LivenessState.SPOOF:
                dec = PadDecision.PRESENTATION_ATTACK
            elif target_res.state == LivenessState.ERROR:
                dec = PadDecision.PROCESSING_ERROR
            else:
                dec = PadDecision.UNCERTAIN

        live_score = float(target_res.score)
        spoof_score = round(max(0.0, min(1.0, 1.0 - live_score)), 2)

        if dec == PadDecision.BONA_FIDE:
            sec_state = DetectionSecurityState.LIVE
            stat_text = "LIVE"
            card_col = COLOR_LIVE
            card_reason = "Live face verified"

            if temporal_obs is not None:
                if temporal_obs.state == TemporalLivenessState.PAD_CONFLICT:
                    sec_state = DetectionSecurityState.UNCERTAIN
                    stat_text = "CONFLICT"
                    card_col = COLOR_UNCERTAIN
                    card_reason = f"Liveness conflict: {temporal_obs.reason}"
                elif temporal_obs.state == TemporalLivenessState.TEMPORAL_SPOOF:
                    dec = PadDecision.PRESENTATION_ATTACK
                    sec_state = DetectionSecurityState.NOT_LIVE
                    stat_text = "NOT LIVE"
                    card_col = COLOR_SPOOF
                    card_reason = f"Temporal spoof: {temporal_obs.reason}"
                elif temporal_obs.state == TemporalLivenessState.TEMPORAL_LIVE:
                    sec_state = DetectionSecurityState.LIVE
                    stat_text = "LIVE"
                    card_col = COLOR_LIVE
                    card_reason = "Live face verified (passive + temporal)"
                elif temporal_obs.state in (
                    TemporalLivenessState.COLLECTING,
                    TemporalLivenessState.PENDING,
                    TemporalLivenessState.EVALUATING,
                    TemporalLivenessState.INSUFFICIENT_HISTORY,
                ):
                    sec_state = DetectionSecurityState.PAD_PENDING
                    stat_text = "ANALYZING..."
                    card_col = COLOR_PENDING
                    card_reason = f"Temporal evidence accumulating ({temporal_obs.observation_count} obs)"
                else:
                    sec_state = DetectionSecurityState.UNCERTAIN
                    stat_text = "UNCERTAIN"
                    card_col = COLOR_UNCERTAIN
                    card_reason = f"Temporal uncertain: {temporal_obs.reason}"

            return PadVisualStatus(
                decision=dec,
                status_text=stat_text,
                live_score=live_score,
                spoof_score=spoof_score,
                attack_type=AttackType.NONE,
                quality_level=q_level_str,
                quality_score=q_score,
                reason=card_reason,
                is_stale=False,
                is_pending=False,
                color=card_col,
                security_state=sec_state,
                face_size=face_size,
                blur_val=blur_val,
                brightness_val=brightness_val,
                pose_yaw=pose_yaw,
                pose_pitch=pose_pitch,
                detector_confidence=det_conf,
                flags=flags,
                model_info=model_info,
                raw_logits=raw_logits,
                temporal_state=t_state,
                temporal_live_score=t_live,
                temporal_spoof_score=t_spoof,
                temporal_window_s=t_win,
                temporal_obs_count=t_obs,
                temporal_motion_px=t_mot,
                temporal_pose_std=t_pose,
                temporal_pad_consistency=t_pad,
                temporal_reason=t_reason,
            )
        elif dec == PadDecision.PRESENTATION_ATTACK:
            return PadVisualStatus(
                decision=dec,
                status_text="NOT LIVE",
                live_score=live_score,
                spoof_score=spoof_score,
                attack_type=target_res.attack_type,
                quality_level=q_level_str,
                quality_score=q_score,
                reason=target_res.reason or "Presentation attack detected",
                is_stale=False,
                is_pending=False,
                color=COLOR_SPOOF,
                security_state=DetectionSecurityState.NOT_LIVE,
                face_size=face_size,
                blur_val=blur_val,
                brightness_val=brightness_val,
                pose_yaw=pose_yaw,
                pose_pitch=pose_pitch,
                detector_confidence=det_conf,
                flags=flags,
                model_info=model_info,
                raw_logits=raw_logits,
                temporal_state=t_state,
                temporal_live_score=t_live,
                temporal_spoof_score=t_spoof,
                temporal_window_s=t_win,
                temporal_obs_count=t_obs,
                temporal_motion_px=t_mot,
                temporal_pose_std=t_pose,
                temporal_pad_consistency=t_pad,
                temporal_reason=t_reason,
            )
        elif dec == PadDecision.PROCESSING_ERROR:
            return PadVisualStatus(
                decision=dec,
                status_text="PAD ERROR",
                live_score=live_score,
                spoof_score=spoof_score,
                attack_type=AttackType.NONE,
                quality_level=q_level_str,
                quality_score=q_score,
                reason=target_res.reason or "PAD inference failed",
                is_stale=False,
                is_pending=False,
                color=COLOR_ERROR,
                security_state=DetectionSecurityState.PAD_ERROR,
                face_size=face_size,
                blur_val=blur_val,
                brightness_val=brightness_val,
                pose_yaw=pose_yaw,
                pose_pitch=pose_pitch,
                detector_confidence=det_conf,
                flags=flags,
                model_info=model_info,
                raw_logits=raw_logits,
                temporal_state=t_state,
                temporal_live_score=t_live,
                temporal_spoof_score=t_spoof,
                temporal_window_s=t_win,
                temporal_obs_count=t_obs,
                temporal_motion_px=t_mot,
                temporal_pose_std=t_pose,
                temporal_pad_consistency=t_pad,
                temporal_reason=t_reason,
            )
        else:
            return PadVisualStatus(
                decision=dec,
                status_text="UNCERTAIN",
                live_score=live_score,
                spoof_score=spoof_score,
                attack_type=AttackType.NONE,
                quality_level=q_level_str,
                quality_score=q_score,
                reason=target_res.reason or "Inconclusive liveness signals",
                is_stale=False,
                is_pending=False,
                color=COLOR_UNCERTAIN,
                security_state=DetectionSecurityState.UNCERTAIN,
                face_size=face_size,
                blur_val=blur_val,
                brightness_val=brightness_val,
                pose_yaw=pose_yaw,
                pose_pitch=pose_pitch,
                detector_confidence=det_conf,
                flags=flags,
                model_info=model_info,
                raw_logits=raw_logits,
                temporal_state=t_state,
                temporal_live_score=t_live,
                temporal_spoof_score=t_spoof,
                temporal_window_s=t_win,
                temporal_obs_count=t_obs,
                temporal_motion_px=t_mot,
                temporal_pose_std=t_pose,
                temporal_pad_consistency=t_pad,
                temporal_reason=t_reason,
            )

    def _draw_pad_card(
        self,
        image: np.ndarray,
        bbox: tuple[int, int, int, int],
        track_id: Optional[TrackId],
        status: PadVisualStatus,
    ) -> None:
        """Render the status card beside the face bounding box."""
        x1, y1, x2, y2 = bbox
        frame_h, frame_w = image.shape[:2]

        # 1. Prominent visual border on spoofed faces
        if self._highlight_spoof_box and status.decision == PadDecision.PRESENTATION_ATTACK:
            cv2.rectangle(image, (x1, y1), (x2, y2), COLOR_SPOOF, 2)
            # Corner accent brackets
            corner_len = min(15, (x2 - x1) // 4)
            cv2.line(image, (x1, y1), (x1 + corner_len, y1), COLOR_SPOOF, 3)
            cv2.line(image, (x1, y1), (x1, y1 + corner_len), COLOR_SPOOF, 3)
            cv2.line(image, (x2, y1), (x2 - corner_len, y1), COLOR_SPOOF, 3)
            cv2.line(image, (x2, y1), (x2, y1 + corner_len), COLOR_SPOOF, 3)
            cv2.line(image, (x1, y2), (x1 + corner_len, y2), COLOR_SPOOF, 3)
            cv2.line(image, (x1, y2), (x1, y2 - corner_len), COLOR_SPOOF, 3)
            cv2.line(image, (x2, y2), (x2 - corner_len, y2), COLOR_SPOOF, 3)
            cv2.line(image, (x2, y2), (x2, y2 - corner_len), COLOR_SPOOF, 3)

        # 2. Build card text lines based on mode
        lines: list[tuple[str, tuple[int, int, int], float, int]] = []
        # Each line: (text, color, scale, thickness)
        id_str = f"Track ID: {track_id}" if track_id is not None else "Face"

        if self._mode == "simple":
            # Compact mode
            lines.append((f"{id_str} | {status.status_text}", status.color, 0.46, 1))
            if self._show_scores:
                if status.decision == PadDecision.PRESENTATION_ATTACK and status.spoof_score is not None:
                    lines.append((f"Spoof: {status.spoof_score:.2f}", COLOR_TEXT_SUB, 0.40, 1))
                elif status.live_score is not None:
                    lines.append((f"Live: {status.live_score:.2f}", COLOR_TEXT_SUB, 0.40, 1))
        else:
            # Detailed mode with complete quality diagnostics
            lines.append((id_str, COLOR_TEXT_MAIN, 0.48, 1))
            lines.append(("Face: DETECTED", (0, 220, 220), 0.40, 1))

            if status.decision == PadDecision.INSUFFICIENT_QUALITY:
                lines.append(("Quality: INSUFFICIENT", COLOR_QUALITY, 0.48, 2))
                if status.flags:
                    flag_str = ", ".join(status.flags[:3])
                    lines.append((f"Reason: {flag_str}", COLOR_TEXT_SUB, 0.38, 1))
                elif status.reason:
                    lines.append((f"Reason: {status.reason[:28]}", COLOR_TEXT_SUB, 0.38, 1))
                lines.append(("PAD: SKIPPED", COLOR_PENDING, 0.40, 1))
            else:
                if self._show_quality and status.quality_level:
                    q_str = f"Quality: {status.quality_level}"
                    if status.quality_score is not None:
                        q_str += f" ({status.quality_score:.2f})"
                    lines.append((q_str, COLOR_TEXT_SUB, 0.40, 1))
                lines.append((f"PAD: {status.status_text}", status.color, 0.50, 2))

            # Granular metrics diagnostics
            if status.face_size is not None:
                lines.append((f"Face Size: {status.face_size[0]}x{status.face_size[1]}", COLOR_TEXT_SUB, 0.36, 1))
            if status.blur_val is not None:
                lines.append((f"Blur: {status.blur_val:.1f}", COLOR_TEXT_SUB, 0.36, 1))
            if status.brightness_val is not None:
                lines.append((f"Brightness: {status.brightness_val:.1f}", COLOR_TEXT_SUB, 0.36, 1))
            if status.pose_yaw is not None and status.pose_pitch is not None:
                lines.append((f"Pose: Yaw {status.pose_yaw:+.0f}\u00b0, Pitch {status.pose_pitch:+.0f}\u00b0", COLOR_TEXT_SUB, 0.36, 1))
            if status.detector_confidence is not None:
                lines.append((f"Detector Conf: {status.detector_confidence:.2f}", COLOR_TEXT_SUB, 0.36, 1))

            # Liveness scores
            if status.decision != PadDecision.INSUFFICIENT_QUALITY and not status.is_pending:
                if self._show_scores and status.live_score is not None and status.spoof_score is not None:
                    if status.decision == PadDecision.PRESENTATION_ATTACK:
                        lines.append((f"Spoof: {status.spoof_score:.2f}  Live: {status.live_score:.2f}", COLOR_TEXT_SUB, 0.38, 1))
                        if (
                            self._show_attack_type
                            and status.attack_type not in (AttackType.NONE, AttackType.UNKNOWN_ATTACK)
                        ):
                            lines.append((f"Type: [{status.attack_type.value}]", COLOR_SPOOF, 0.38, 1))
                    else:
                        lines.append((f"Live: {status.live_score:.2f}  Spoof: {status.spoof_score:.2f}", COLOR_TEXT_SUB, 0.38, 1))

                # Diagnostic model & logits overlay
                if status.model_info:
                    lines.append((f"Model: {status.model_info}", COLOR_TEXT_SUB, 0.35, 1))
                if status.raw_logits and len(status.raw_logits) >= 3:
                    logits_str = f"Logits: [{status.raw_logits[0]:.1f}, {status.raw_logits[1]:.1f}, {status.raw_logits[2]:.1f}]"
                    lines.append((logits_str, COLOR_TEXT_SUB, 0.35, 1))

            # Phase 6 Temporal PAD Diagnostics
            if status.temporal_state is not None:
                t_state = status.temporal_state
                if t_state == TemporalLivenessState.TEMPORAL_LIVE:
                    t_col = COLOR_LIVE
                    t_label = "LIVE"
                elif t_state in (TemporalLivenessState.TEMPORAL_SPOOF, TemporalLivenessState.PAD_CONFLICT):
                    t_col = COLOR_SPOOF
                    t_label = "SPOOF" if t_state == TemporalLivenessState.TEMPORAL_SPOOF else "CONFLICT"
                elif t_state in (TemporalLivenessState.COLLECTING, TemporalLivenessState.PENDING):
                    t_col = COLOR_PENDING
                    t_label = t_state.value.upper()
                else:
                    t_col = COLOR_UNCERTAIN
                    t_label = t_state.value.upper()

                lines.append((f"Temporal: {t_label}", t_col, 0.44, 2 if t_state in (TemporalLivenessState.TEMPORAL_LIVE, TemporalLivenessState.TEMPORAL_SPOOF) else 1))
                if status.temporal_obs_count is not None and status.temporal_window_s is not None:
                    lines.append((f"Win: {status.temporal_window_s:.1f}s | Obs: {status.temporal_obs_count}", COLOR_TEXT_SUB, 0.35, 1))
                if status.temporal_motion_px is not None:
                    lines.append((f"Motion: {status.temporal_motion_px:.1f}px", COLOR_TEXT_SUB, 0.35, 1))
                if status.temporal_pose_std is not None and status.temporal_pose_std > 0:
                    lines.append((f"Pose \u03c3: {status.temporal_pose_std:.1f}\u00b0", COLOR_TEXT_SUB, 0.35, 1))
                if status.temporal_live_score is not None and t_state not in (TemporalLivenessState.COLLECTING, TemporalLivenessState.PENDING):
                    lines.append((f"T-Score: {status.temporal_live_score:.2f}", COLOR_TEXT_SUB, 0.35, 1))

        # 3. Compute card dimensions
        line_heights: list[int] = []
        max_line_w = 0
        font = cv2.FONT_HERSHEY_SIMPLEX

        for txt, _, scale, thick in lines:
            (tw, th), baseline = cv2.getTextSize(txt, font, scale, thick)
            max_line_w = max(max_line_w, tw)
            line_heights.append(th + 6)

        pad_x = 8
        pad_y = 6
        card_w = max_line_w + (pad_x * 2)
        card_h = sum(line_heights) + (pad_y * 2)

        # 4. Determine card placement (beside right -> fallback left -> fallback top)
        card_x = x2 + 8
        card_y = y1

        if self._position == "top" or (card_x + card_w > frame_w and (x1 - card_w - 8) < 0):
            # Place top
            card_x = max(0, min(frame_w - card_w, x1))
            card_y = max(0, y1 - card_h - 6)
        elif card_x + card_w > frame_w:
            # Fallback to left
            card_x = max(0, x1 - card_w - 8)
        else:
            # Right side placement
            card_x = x2 + 8

        # Clamp vertically within frame
        card_y = max(0, min(frame_h - card_h, card_y))

        # 5. Render semi-transparent card background
        card_x2 = min(frame_w, card_x + card_w)
        card_y2 = min(frame_h, card_y + card_h)

        overlay = image.copy()
        cv2.rectangle(overlay, (card_x, card_y), (card_x2, card_y2), COLOR_BG, -1)
        cv2.addWeighted(overlay, 0.85, image, 0.15, 0, image)

        # 6. Card border in status color
        cv2.rectangle(image, (card_x, card_y), (card_x2, card_y2), status.color, 1)

        # 7. Render text lines inside card
        cur_y = card_y + pad_y
        for txt, col, scale, thick in lines:
            (tw, th), _ = cv2.getTextSize(txt, font, scale, thick)
            cur_y += th + 2
            cv2.putText(
                image,
                txt,
                (card_x + pad_x, cur_y),
                font,
                scale,
                col,
                thick,
                cv2.LINE_AA,
            )
            cur_y += 4

    def _draw_debug_pip(self, image: np.ndarray, face_item: Any) -> None:
        """Render Picture-in-Picture PAD debug crop visualization."""
        bbox, _ = self._extract_bbox_and_track_id(face_item)
        if bbox is None:
            return
        x1, y1, x2, y2 = bbox
        box = BoundingBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2))

        # 1. Scaled boundary overlay on face
        scaled_coords = get_scaled_crop_bbox(image.shape[:2], box, scale=2.7)
        if scaled_coords is not None:
            sx1, sy1, sx2, sy2 = scaled_coords
            cv2.rectangle(image, (sx1, sy1), (sx2, sy2), (255, 255, 0), 1)

        # 2. Extract 80x80 model input crop
        crop_80 = extract_scaled_face_crop(image, box, scale=2.7, output_size=(80, 80))
        if crop_80 is None:
            return

        # 3. PiP panel at bottom-right
        fh, fw = image.shape[:2]
        pip_w, pip_h = 100, 115
        px1 = fw - pip_w - 10
        py1 = fh - pip_h - 10
        px2 = px1 + pip_w
        py2 = py1 + pip_h

        if px1 < 0 or py1 < 0:
            return

        # Background
        cv2.rectangle(image, (px1, py1), (px2, py2), COLOR_BG, -1)
        cv2.rectangle(image, (px1, py1), (px2, py2), (255, 255, 0), 1)

        # Title
        cv2.putText(
            image,
            "PAD 80x80",
            (px1 + 8, py1 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )

        # Blit 80x80 crop
        crop_x = px1 + 10
        crop_y = py1 + 24
        image[crop_y : crop_y + 80, crop_x : crop_x + 80] = crop_80
        cv2.rectangle(image, (crop_x, crop_y), (crop_x + 80, crop_y + 80), (180, 180, 180), 1)

    def _prune_cache(self, tracks: list[Track], now: float) -> None:
        """Prune inactive tracks from cache to bound memory."""
        self._last_prune_mono = now
        active_ids = {t.track_id for t in tracks if getattr(t, "track_id", None) is not None}
        with self._lock:
            expired_ids = [
                tid for tid, entry in self._cache.items()
                if tid not in active_ids and (now - entry.cached_mono) > 10.0
            ]
            for tid in expired_ids:
                del self._cache[tid]
