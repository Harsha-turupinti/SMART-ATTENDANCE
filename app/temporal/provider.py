"""Temporal liveness provider implementing the Phase 6 decision engine.

Manages multi-track observation buffers, state machines, feature computation,
and produces TemporalLivenessObservation contracts per track.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import threading
import time
from typing import Optional

from app.config.schema import TemporalLivenessConfig
from app.core.contracts import (
    FaceDetection,
    FaceQuality,
    Frame,
    LivenessResult,
    TemporalLivenessObservation,
    TemporalObservationEntry,
)
from app.core.types import (
    LivenessState,
    PadDecision,
    TemporalLivenessState,
    TrackId,
    TrackStability,
)
from app.temporal.buffer import TemporalBuffer
from app.temporal.features import (
    extract_bbox_motion,
    extract_frame_interval_stats,
    extract_pad_score_consistency,
    extract_pose_dynamics,
)
from app.temporal.state_machine import TemporalStateMachine

logger = logging.getLogger(__name__)


class TemporalLivenessProvider:
    """Production provider for Phase 6 Spatiotemporal Liveness & Anti-Spoofing.

    Maintains per-track rolling windows of observations, extracts motion/pose/score
    trajectories, evaluates a hysteresis state machine, and emits strongly-typed
    TemporalLivenessObservation contracts.
    """

    def __init__(
        self,
        config: TemporalLivenessConfig,
        source_id: str = "default",
    ) -> None:
        self._config = config
        self._source_id = source_id
        self._buffer = TemporalBuffer(
            window_duration_seconds=config.window_duration_seconds,
            max_observations=config.max_observations,
        )
        self._state_machines: dict[TrackId, TemporalStateMachine] = {}
        self._last_eval_time: dict[TrackId, datetime] = {}
        self._cached_results: dict[TrackId, TemporalLivenessObservation] = {}
        self._lock = threading.RLock()
        self._initialized = False

    @property
    def config(self) -> TemporalLivenessConfig:
        return self._config

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def initialize(self) -> None:
        """Initialize the provider."""
        with self._lock:
            self._buffer.clear()
            self._state_machines.clear()
            self._last_eval_time.clear()
            self._cached_results.clear()
            self._initialized = True
            logger.info("TemporalLivenessProvider initialized successfully.")

    def observe(
        self,
        track_id: TrackId,
        face: FaceDetection,
        frame: Frame,
        quality: Optional[FaceQuality] = None,
        passive_pad_result: Optional[LivenessResult] = None,
    ) -> None:
        """Record a single frame observation for a tracked face.

        Args:
            track_id: Identifier of the track.
            face: Face detection with bbox and optional pose.
            frame: Video frame with timestamp and frame_id.
            quality: Face quality assessment (if available).
            passive_pad_result: Phase 5 passive PAD outcome (if available).
        """
        if not self._config.enabled:
            return

        with self._lock:
            ts = frame.timestamp if frame.timestamp.tzinfo else frame.timestamp.replace(tzinfo=timezone.utc)

            # Extract pose angles from quality or face if available
            yaw = 0.0
            pitch = 0.0
            roll = 0.0
            if quality is not None:
                yaw = getattr(quality, "yaw", 0.0)
                pitch = getattr(quality, "pitch", 0.0)
                roll = getattr(quality, "roll", 0.0)
            elif face is not None and hasattr(face, "pose") and face.pose is not None:
                yaw = getattr(face.pose, "yaw", 0.0)
                pitch = getattr(face.pose, "pitch", 0.0)
                roll = getattr(face.pose, "roll", 0.0)

            landmarks_avail = False
            if face is not None:
                landmarks_avail = getattr(face, "has_landmarks", False) or (getattr(face, "landmarks", None) is not None)

            # Extract quality metrics
            q_score = 0.0
            q_usable = False
            if quality is not None:
                q_score = getattr(quality, "overall_score", None) or getattr(quality, "score", 0.0)
                q_usable = getattr(quality, "is_usable", False)

            # Extract passive PAD metrics
            pad_score: Optional[float] = None
            pad_decision: Optional[PadDecision] = None
            pad_conf: Optional[float] = None
            if passive_pad_result is not None:
                pad_score = passive_pad_result.score
                pad_conf = passive_pad_result.confidence
                # Map liveness result state to PadDecision if possible
                if getattr(passive_pad_result, "decision", None) is not None:
                    pad_decision = passive_pad_result.decision
                elif getattr(passive_pad_result, "is_live", False):
                    pad_decision = PadDecision.BONA_FIDE
                elif getattr(passive_pad_result, "state", None) == LivenessState.SPOOF:
                    pad_decision = PadDecision.PRESENTATION_ATTACK
                else:
                    pad_decision = PadDecision.UNCERTAIN

            entry = TemporalObservationEntry(
                track_id=track_id,
                frame_id=frame.frame_id,
                timestamp=ts,
                face_bbox=face.bbox,
                detection_confidence=face.confidence,
                yaw=yaw,
                pitch=pitch,
                roll=roll,
                quality_score=q_score,
                quality_usable=q_usable,
                passive_pad_score=pad_score,
                passive_pad_decision=pad_decision,
                passive_pad_confidence=pad_conf,
                landmarks_available=landmarks_avail,
            )

            self._buffer.add_observation(entry)

            if track_id not in self._state_machines:
                self._state_machines[track_id] = TemporalStateMachine(self._config)

    def evaluate(
        self,
        track_id: TrackId,
        frame_id: int,
        timestamp: Optional[datetime] = None,
    ) -> TemporalLivenessObservation:
        """Evaluate temporal liveness for a tracked face.

        Args:
            track_id: Identifier of the track.
            frame_id: Current frame sequence number.
            timestamp: Evaluation timestamp (defaults to UTC now).

        Returns:
            Strongly-typed TemporalLivenessObservation.
        """
        start_t = time.perf_counter()

        now = timestamp if timestamp is not None else datetime.now(timezone.utc)
        now_utc = now if now.tzinfo else now.replace(tzinfo=timezone.utc)

        with self._lock:
            # Check sampling interval rate limiting
            last_t = self._last_eval_time.get(track_id)
            if last_t is not None and track_id in self._cached_results:
                gap_ms = (now_utc - last_t).total_seconds() * 1000.0
                if gap_ms < self._config.sampling_interval_ms:
                    # Return cached result with updated frame_id and current timestamp
                    cached = self._cached_results[track_id]
                    return cached.model_copy(
                        update={"frame_id": frame_id, "timestamp": now_utc}
                    )

            if not self._config.enabled:
                return TemporalLivenessObservation(
                    source_id=self._source_id,
                    track_id=track_id,
                    frame_id=frame_id,
                    timestamp=now_utc,
                    state=TemporalLivenessState.PENDING,
                    reason="Temporal liveness disabled",
                    reason_codes=["disabled"],
                )

            try:
                window = self._buffer.get_window(track_id)
                obs_count = len(window)

                if track_id not in self._state_machines:
                    self._state_machines[track_id] = TemporalStateMachine(self._config)

                sm = self._state_machines[track_id]

                # Run state machine transition
                new_state = sm.update(window, now_utc)

                # Extract window summary features
                mean_disp, std_disp, _ = extract_bbox_motion(window)
                yaw_std, pitch_std, _ = extract_pose_dynamics(window)
                pad_mean, pad_std, _, _, is_cons_live, is_cons_spoof = extract_pad_score_consistency(
                    window,
                    min_frames=self._config.min_pad_consistent_frames,
                    live_fraction_threshold=self._config.live_pad_fraction_threshold,
                    spoof_fraction_threshold=self._config.spoof_pad_fraction_threshold,
                )
                _, _, eff_fps = extract_frame_interval_stats(window)
                win_duration = self._buffer.get_track_duration(track_id)

                w_start = window[0].timestamp if window else None
                w_end = window[-1].timestamp if window else None

                latency_ms = (time.perf_counter() - start_t) * 1000.0

                obs = TemporalLivenessObservation(
                    source_id=self._source_id,
                    track_id=track_id,
                    frame_id=frame_id,
                    timestamp=now_utc,
                    window_start_timestamp=w_start,
                    window_end_timestamp=w_end,
                    state=new_state,
                    temporal_live_score=sm.live_score,
                    temporal_spoof_score=sm.spoof_score,
                    temporal_uncertainty=sm.uncertainty,
                    window_duration_s=win_duration,
                    observation_count=obs_count,
                    effective_fps=eff_fps,
                    track_stability=sm.stability,
                    bbox_motion_mean_px=mean_disp,
                    bbox_motion_std_px=std_disp,
                    pose_variation_yaw=yaw_std,
                    pose_variation_pitch=pitch_std,
                    passive_pad_score_mean=pad_mean,
                    passive_pad_score_std=pad_std,
                    passive_pad_consistent_live=is_cons_live,
                    passive_pad_consistent_spoof=is_cons_spoof,
                    provider_name="temporal_decision_engine",
                    model_name="multi_signal_classical",
                    model_version="1.0.0",
                    latency_ms=latency_ms,
                    reason=sm.reason,
                    reason_codes=sm.reason_codes,
                )

                self._cached_results[track_id] = obs
                self._last_eval_time[track_id] = now_utc

                if self._config.diagnostic_logging:
                    logger.debug(
                        f"[TemporalPAD] Track {track_id} | State: {new_state} | "
                        f"LiveScore: {sm.live_score:.2f} | SpoofScore: {sm.spoof_score:.2f} | "
                        f"Obs: {obs_count} | Disp: {mean_disp:.1f}px | PoseStd: {yaw_std:.1f}°/{pitch_std:.1f}°"
                    )

                return obs

            except Exception as exc:
                latency_ms = (time.perf_counter() - start_t) * 1000.0
                logger.error(f"Error evaluating temporal liveness for track {track_id}: {exc}", exc_info=True)
                return TemporalLivenessObservation(
                    source_id=self._source_id,
                    track_id=track_id,
                    frame_id=frame_id,
                    timestamp=now_utc,
                    state=TemporalLivenessState.UNCERTAIN,
                    latency_ms=latency_ms,
                    reason=f"Evaluation error: {exc}",
                    reason_codes=["error"],
                    error=str(exc),
                )

    def expire_track(self, track_id: TrackId) -> None:
        """Clear and remove all temporal history for an expired or terminated track."""
        with self._lock:
            self._buffer.expire_track(track_id)
            self._state_machines.pop(track_id, None)
            self._last_eval_time.pop(track_id, None)
            self._cached_results.pop(track_id, None)

    def shutdown(self) -> None:
        """Shutdown the temporal provider and clean up resources."""
        with self._lock:
            self._buffer.clear()
            self._state_machines.clear()
            self._last_eval_time.clear()
            self._cached_results.clear()
            self._initialized = False
            logger.info("TemporalLivenessProvider shutdown completed.")
