"""Comprehensive face quality assessment engine (7 quality dimensions).

Assesses:
1. Size / Resolution (pixel dimensions & relative frame coverage)
2. Sharpness / Blur (Laplacian variance with calibrated webcam thresholds)
3. Exposure / Illumination (YUV luminance & lateral symmetry)
4. Head Pose (Euler angles: pitch, yaw, roll with classroom tolerance)
5. Occlusion Heuristic (landmark spacing & boundary clipping check)
6. Landmark Plausibility (anthropometric geometry consistency)
7. Detection Confidence (raw detector score)

Produces strongly-typed FaceQualityResult with:
- Hard failure vs. soft degradation decision logic
- Explanatory defect flags
- Per-track temporal quality smoothing & hysteresis
- Clean separation of quality from downstream PAD liveness
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
import time
from typing import Optional

import cv2
import numpy as np

from app.config.schema import FaceQualityConfig
from app.core.contracts import FaceDetection, FaceObservation, FaceQuality, FaceQualityResult, Frame
from app.core.interfaces import FaceQualityAnalyzer
from app.core.types import BlurState, ExposureState, FaceQualityLevel, PoseState, TrackId
from app.face.pose import classify_pose, estimate_head_pose

logger = logging.getLogger("smart_attendance.face.quality")


@dataclass
class _TrackQualityState:
    """Internal state for per-track quality smoothing & hysteresis."""

    smoothed_score: float
    prev_is_usable: bool
    last_seen_mono: float


class DefaultFaceQualityAnalyzer(FaceQualityAnalyzer):
    """Production face quality analyzer evaluating 7 dimensions with hard/soft gating."""

    def __init__(self, config: Optional[FaceQualityConfig] = None) -> None:
        self._config = config or FaceQualityConfig()
        self._track_states: dict[TrackId, _TrackQualityState] = {}
        self._lock = threading.Lock()
        self._last_cleanup_mono = time.monotonic()

    @property
    def config(self) -> FaceQualityConfig:
        return self._config

    def initialize(self) -> None:
        """No-op initialization for provider interface compatibility."""
        pass

    def analyze(self, face: FaceDetection, frame: Frame) -> FaceQuality:
        """Legacy FaceQuality contract adapter."""
        res = self.analyze_result(face, frame)
        return res.to_legacy_quality()

    def analyze_result(
        self,
        face: FaceDetection | FaceObservation,
        frame: Frame,
    ) -> FaceQualityResult:
        """Analyze face crop and landmarks across 7 dimensions."""
        cfg = self._config
        det = face.to_face_detection() if isinstance(face, FaceObservation) else face
        track_id = getattr(face, "track_id", None) or det.track_id

        # 1. Size extraction & validation
        fw = det.bbox.width
        fh = det.bbox.height
        min_dim = min(fw, fh)

        if frame.image is None or frame.image.size == 0 or min_dim <= 2.0:
            return FaceQualityResult(
                score=0.0,
                level=FaceQualityLevel.UNUSABLE,
                is_usable=False,
                face_size=float(fw * fh),
                blur_state=BlurState.SEVERE_BLUR,
                exposure_state=ExposureState.UNDEREXPOSED,
                pose_state=PoseState.UNACCEPTABLE,
                landmarks_valid=False,
                ready_for_liveness=False,
                ready_for_recognition=False,
                flags=["EMPTY_FRAME" if frame.image is None or frame.image.size == 0 else "DEGENERATE_BBOX"],
            )

        # Crop face
        h_frame, w_frame = frame.image.shape[:2]
        x1 = max(0, int(np.floor(det.bbox.x1)))
        y1 = max(0, int(np.floor(det.bbox.y1)))
        x2 = min(w_frame, int(np.ceil(det.bbox.x2)))
        y2 = min(h_frame, int(np.ceil(det.bbox.y2)))

        if x2 <= x1 or y2 <= y1:
            return FaceQualityResult(
                score=0.0,
                level=FaceQualityLevel.UNUSABLE,
                is_usable=False,
                face_size=float(fw * fh),
                blur_state=BlurState.SEVERE_BLUR,
                exposure_state=ExposureState.UNDEREXPOSED,
                pose_state=PoseState.UNACCEPTABLE,
                landmarks_valid=False,
                ready_for_liveness=False,
                ready_for_recognition=False,
                flags=["OUT_OF_BOUNDS"],
            )

        crop = frame.image[y1:y2, x1:x2]
        hard_failures: list[str] = []
        defect_flags: list[str] = []

        # -------------------------------------------------------------
        # Dimension 1: Face Size & Resolution
        # -------------------------------------------------------------
        # Absolute safety minimum: 24px is physically insufficient for biometric analysis
        size_score = float(np.clip(min_dim / 112.0, 0.0, 1.0))
        if min_dim < 24.0 or min_dim < cfg.min_face_size:
            hard_failures.append("TOO_SMALL")
        elif min_dim < 40.0:
            defect_flags.append("SMALL_FACE")

        # -------------------------------------------------------------
        # Dimension 2: Sharpness / Blur (Laplacian Variance)
        # -------------------------------------------------------------
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.shape[2] == 3 else crop
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        # Calibrated webcam mapping:
        # lap_var >= 55.0 -> sharp; 20.0-55.0 -> acceptable; < 10.0 -> severe blur
        sharp_score = float(np.clip((lap_var - 10.0) / 70.0, 0.0, 1.0))

        if lap_var >= 55.0:
            blur_state = BlurState.SHARP
        elif lap_var >= cfg.min_sharpness:
            blur_state = BlurState.MILD_BLUR
        else:
            blur_state = BlurState.SEVERE_BLUR

        if lap_var < 10.0:
            hard_failures.append("SEVERE_BLUR")
        elif lap_var < cfg.min_sharpness:
            defect_flags.append("BLURRY")

        # -------------------------------------------------------------
        # Dimension 3: Exposure & Illumination (YUV Luminance)
        # -------------------------------------------------------------
        if crop.shape[2] == 3:
            yuv = cv2.cvtColor(crop, cv2.COLOR_BGR2YUV)
            y_channel = yuv[:, :, 0]
        else:
            y_channel = gray

        mean_lum = float(np.mean(y_channel))
        contrast = float(np.std(y_channel))

        w_half = y_channel.shape[1] // 2
        if w_half > 2:
            left_lum = float(np.mean(y_channel[:, :w_half]))
            right_lum = float(np.mean(y_channel[:, w_half:]))
            lum_diff = abs(left_lum - right_lum)
        else:
            lum_diff = 0.0

        # Calibrated indoor exposure scoring
        if mean_lum < cfg.min_luminance:
            exp_state = ExposureState.UNDEREXPOSED
            exp_score = float(np.clip(mean_lum / max(1.0, cfg.min_luminance), 0.0, 0.4))
            if mean_lum < 15.0 or mean_lum < cfg.min_luminance:
                hard_failures.append("TOO_DARK")
        elif mean_lum > cfg.max_luminance:
            exp_state = ExposureState.OVEREXPOSED
            exp_score = float(np.clip((255.0 - mean_lum) / max(1.0, 255.0 - cfg.max_luminance), 0.0, 0.4))
            if mean_lum > 245.0 or mean_lum > cfg.max_luminance:
                hard_failures.append("OVEREXPOSED")
        elif lum_diff > 75.0:
            exp_state = ExposureState.UNEVEN_LIGHTING
            exp_score = 0.50
            defect_flags.append("UNEVEN_LIGHT")
        else:
            exp_state = ExposureState.WELL_EXPOSED
            # Ideal range ~ [70, 150]
            if 70.0 <= mean_lum <= 150.0:
                exp_score = 1.0
            elif mean_lum < 70.0:
                exp_score = float(np.clip(0.10 + 0.90 * (mean_lum - cfg.min_luminance) / max(1.0, 70.0 - cfg.min_luminance), 0.0, 1.0))
            else:
                exp_score = float(np.clip(0.10 + 0.90 * (cfg.max_luminance - mean_lum) / max(1.0, cfg.max_luminance - 150.0), 0.0, 1.0))

        if mean_lum >= cfg.min_luminance and mean_lum < 40.0:
            defect_flags.append("LOW_LIGHT")
        elif mean_lum <= cfg.max_luminance and mean_lum > 215.0:
            defect_flags.append("HIGH_LIGHT")

        # -------------------------------------------------------------
        # Dimension 4: Head Pose (Euler Angles)
        # -------------------------------------------------------------
        landmarks = det.landmarks
        if landmarks and len(landmarks) >= 5:
            pitch, yaw, roll = estimate_head_pose(landmarks, method="geometric")
        else:
            pitch, yaw, roll = 0.0, 0.0, 0.0

        pose_state = classify_pose(
            pitch, yaw, roll,
            max_pitch=cfg.max_pitch,
            max_yaw=cfg.max_yaw,
            max_roll=cfg.max_roll,
        )

        # Classroom tolerance: mild turns (yaw <= 20, pitch <= 15) incur 0 penalty
        yaw_pen = max(0.0, (abs(yaw) - 20.0) / 35.0)
        pitch_pen = max(0.0, (abs(pitch) - 15.0) / 30.0)
        roll_pen = max(0.0, (abs(roll) - 15.0) / 30.0)
        pose_penalty = min(1.0, yaw_pen + pitch_pen + roll_pen)
        pose_score = float(np.clip(1.0 - pose_penalty, 0.0, 1.0))

        # Check pose limits: respect configured max, with hard limits on profile/away
        if abs(yaw) > cfg.max_yaw:
            hard_failures.append("EXTREME_YAW")
        elif abs(yaw) > 35.0:
            defect_flags.append("HIGH_YAW")

        if abs(pitch) > cfg.max_pitch:
            hard_failures.append("EXTREME_PITCH")
        elif abs(pitch) > 28.0:
            defect_flags.append("HIGH_PITCH")

        if abs(roll) > cfg.max_roll:
            hard_failures.append("EXTREME_ROLL")
        elif abs(roll) > 28.0:
            defect_flags.append("HIGH_ROLL")

        # -------------------------------------------------------------
        # Dimension 5: Occlusion & Boundary Clipping Heuristic
        # -------------------------------------------------------------
        occlusion_score = 0.0
        if landmarks and len(landmarks) >= 5:
            le, re, nose, lm, rm = landmarks[:5]
            eye_dist = float(np.hypot(re.x - le.x, re.y - le.y))
            mouth_dist = float(np.hypot(rm.x - lm.x, rm.y - lm.y))

            if eye_dist > 1.0:
                ratio = mouth_dist / eye_dist
                if ratio < 0.25 or ratio > 2.8:
                    occlusion_score += 0.30

            # Only check boundary clipping if face bounding box touches actual FRAME edge
            touches_frame_bottom = y2 >= (h_frame - 2)
            if touches_frame_bottom and (lm.y >= (h_frame - 3) or rm.y >= (h_frame - 3)):
                occlusion_score += 0.35

        if occlusion_score > cfg.max_occlusion:
            hard_failures.append("HEAVY_OCCLUSION")
        elif occlusion_score > 0.30:
            defect_flags.append("PARTIAL_OCCLUSION")

        # -------------------------------------------------------------
        # Dimension 6: Landmark Anthropometric Plausibility
        # -------------------------------------------------------------
        lm_plausible = True
        if landmarks and len(landmarks) >= 5:
            le, re, nose, lm, rm = landmarks[:5]
            # Left eye x should be strictly less than right eye x in normal view
            # and nose should not be above both eyes
            if (le.x >= re.x) or (nose.y < min(le.y, re.y)):
                lm_plausible = False

        if not lm_plausible:
            hard_failures.append("IMPLAUSIBLE_LANDMARKS")

        lm_score = 1.0 if lm_plausible else 0.2

        # -------------------------------------------------------------
        # Dimension 7: Detector Confidence
        # -------------------------------------------------------------
        conf_score = float(np.clip(det.confidence, 0.0, 1.0))
        if det.confidence < 0.30:
            hard_failures.append("LOW_CONFIDENCE")
        elif det.confidence < 0.50:
            defect_flags.append("LOW_CONFIDENCE")

        # -------------------------------------------------------------
        # Composite Quality Score Calculation
        # -------------------------------------------------------------
        overall = (
            0.25 * sharp_score
            + 0.25 * pose_score
            + 0.15 * exp_score
            + 0.15 * size_score
            + 0.10 * lm_score
            + 0.10 * conf_score
            - (0.20 * occlusion_score)
        )
        raw_overall_score = float(np.clip(overall, 0.0, 1.0))

        # -------------------------------------------------------------
        # Temporal Quality Smoothing & Hysteresis (Track-based)
        # -------------------------------------------------------------
        now_mono = time.monotonic()
        is_usable: bool
        overall_score: float

        has_hard_fail = len(hard_failures) > 0

        if track_id is not None and getattr(cfg, "temporal_smoothing", True):
            with self._lock:
                # Periodic pruning of tracks inactive for > 5.0 seconds
                if (now_mono - self._last_cleanup_mono) > 5.0:
                    self._last_cleanup_mono = now_mono
                    expired_tids = [
                        tid for tid, state in self._track_states.items()
                        if (now_mono - state.last_seen_mono) > 5.0
                    ]
                    for tid in expired_tids:
                        del self._track_states[tid]

                state = self._track_states.get(track_id)
                alpha = getattr(cfg, "smoothing_alpha", 0.5)

                if state is None:
                    # New track initialization
                    overall_score = raw_overall_score
                    is_usable = (not has_hard_fail) and (overall_score >= cfg.min_score)
                    self._track_states[track_id] = _TrackQualityState(
                        smoothed_score=overall_score,
                        prev_is_usable=is_usable,
                        last_seen_mono=now_mono,
                    )
                else:
                    # Smooth score with EMA
                    smoothed = alpha * raw_overall_score + (1.0 - alpha) * state.smoothed_score
                    overall_score = smoothed

                    if has_hard_fail:
                        # Hard failure drops usability immediately — fail-closed
                        is_usable = False
                    else:
                        # Hysteresis on usability transition
                        if state.prev_is_usable:
                            # Remain usable unless score drops below (min_score - margin)
                            is_usable = overall_score >= (cfg.min_score - 0.06)
                        else:
                            # Transition to usable requires score >= min_score
                            is_usable = overall_score >= cfg.min_score

                    state.smoothed_score = overall_score
                    state.prev_is_usable = is_usable
                    state.last_seen_mono = now_mono
        else:
            # Stateless evaluation (no track ID or smoothing disabled)
            overall_score = raw_overall_score
            is_usable = (not has_hard_fail) and (overall_score >= cfg.min_score)

        # -------------------------------------------------------------
        # Determine Categorical Level & Explanatory Flags
        # -------------------------------------------------------------
        level = FaceQualityLevel.from_score(overall_score)
        if not is_usable:
            if has_hard_fail or overall_score < 0.20:
                level = FaceQualityLevel.UNUSABLE
            else:
                level = FaceQualityLevel.POOR

        # All defect flags (hard failures first, followed by soft degradation)
        all_flags = list(dict.fromkeys(hard_failures + defect_flags))
        if not is_usable and not all_flags:
            all_flags.append("LOW_QUALITY_SCORE")

        return FaceQualityResult(
            score=round(overall_score, 4),
            level=level,
            sharpness=round(lap_var, 2),
            brightness=round(mean_lum, 2),
            is_usable=is_usable,
            face_size=float(fw * fh),
            blur_state=blur_state,
            exposure_state=exp_state,
            pose_state=pose_state,
            pitch=round(pitch, 2),
            yaw=round(yaw, 2),
            roll=round(roll, 2),
            occlusion_score=round(occlusion_score, 4),
            landmarks_valid=lm_plausible,
            ready_for_liveness=is_usable,
            ready_for_recognition=(is_usable and overall_score >= 0.45),
            flags=all_flags,
        )
