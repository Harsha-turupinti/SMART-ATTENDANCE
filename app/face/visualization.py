"""Visualization utilities for face detection, 5-point landmarks, and quality assessment."""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np

from app.core.contracts import FaceAnalysisResult, FaceDetection, FaceObservation, FaceQualityResult
from app.core.types import DetectionSecurityState, FaceQualityLevel


# Palette for quality levels (BGR)
QUALITY_COLORS = {
    FaceQualityLevel.EXCELLENT: (0, 220, 0),     # Bright Green
    FaceQualityLevel.GOOD: (0, 180, 100),       # Sea Green
    FaceQualityLevel.ACCEPTABLE: (0, 215, 255), # Gold / Yellow
    FaceQualityLevel.POOR: (0, 140, 255),       # Orange
    FaceQualityLevel.UNUSABLE: (0, 0, 220),     # Red
}

LANDMARK_COLORS = {
    "left_eye": (255, 128, 0),    # Blue/Cyan
    "right_eye": (255, 128, 0),
    "nose": (0, 255, 255),        # Yellow
    "left_mouth": (255, 0, 255),  # Magenta
    "right_mouth": (255, 0, 255),
}


class FaceVisualizer:
    """Renders face bounding boxes, 5 facial landmarks, and quality badges on frames."""

    def __init__(
        self,
        draw_landmarks: bool = True,
        draw_quality_badge: bool = True,
        draw_pose_info: bool = True,
        box_thickness: int = 2,
    ) -> None:
        self.draw_landmarks = draw_landmarks
        self.draw_quality_badge = draw_quality_badge
        self.draw_pose_info = draw_pose_info
        self.box_thickness = box_thickness

    def render(
        self,
        frame_bgr: np.ndarray,
        analysis_result: FaceAnalysisResult | list[FaceDetection] | list[FaceObservation],
        qualities: Optional[list[FaceQualityResult] | list[Any]] = None,
        security_statuses: Optional[list[Any] | dict[Any, Any]] = None,
    ) -> np.ndarray:
        """Render face annotations onto a copy of the frame image."""
        if frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr

        canvas = frame_bgr.copy()
        if hasattr(analysis_result, "observations"):
            observations = analysis_result.observations
        elif isinstance(analysis_result, list):
            observations = analysis_result
        else:
            observations = []

        sec_map = {}
        if security_statuses is not None:
            if isinstance(security_statuses, dict):
                sec_map = security_statuses
            else:
                for s in security_statuses:
                    tid = getattr(s, "track_id", None)
                    if tid is not None:
                        sec_map[tid] = s

        for idx, obs in enumerate(observations):
            tid = getattr(obs, "track_id", None)
            sec_status = sec_map.get(tid) if tid is not None else None
            quality = (
                qualities[idx]
                if (qualities is not None and idx < len(qualities))
                else getattr(obs, "quality", None)
            )

            color = (
                QUALITY_COLORS.get(quality.level, (0, 200, 0))
                if quality is not None
                else (0, 255, 0)
            )

            sec_tag = None
            if sec_status is not None:
                sec_state = getattr(sec_status, "security_state", None)
                if sec_state == DetectionSecurityState.LIVE:
                    color = (0, 200, 0)     # Bright Green
                    sec_tag = "LIVE"
                elif sec_state == DetectionSecurityState.NOT_LIVE:
                    color = (0, 0, 230)     # Bright Red
                    sec_tag = "NOT LIVE"
                elif sec_state == DetectionSecurityState.UNCERTAIN:
                    color = (0, 215, 255)   # Gold
                    sec_tag = "UNCERTAIN"
                elif sec_state == DetectionSecurityState.QUALITY_INSUFFICIENT:
                    color = (0, 140, 255)   # Orange
                    sec_tag = "LOW QUALITY"

            # 1. Face bounding box
            x1, y1 = int(obs.bbox.x1), int(obs.bbox.y1)
            x2, y2 = int(obs.bbox.x2), int(obs.bbox.y2)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, self.box_thickness)

            # 2. Five landmarks
            if self.draw_landmarks and obs.landmarks:
                for lm in obs.landmarks:
                    lx, ly = int(round(lm.x)), int(round(lm.y))
                    lm_col = LANDMARK_COLORS.get(lm.name, (0, 255, 255))
                    cv2.circle(canvas, (lx, ly), 3, lm_col, -1, lineType=cv2.LINE_AA)

            # 3. Quality badge & Track ID with explicit LIVE / NOT LIVE label
            if self.draw_quality_badge:
                tid_str = f"T#{obs.track_id}" if obs.track_id is not None else "Face"
                if sec_tag:
                    if quality is not None:
                        q_str = f"{tid_str} | {sec_tag} | {quality.level.value}"
                    else:
                        q_str = f"{tid_str} | {sec_tag}"
                elif quality is not None:
                    q_score = getattr(quality, "overall_score", None) or getattr(quality, "score", 0.0)
                    q_str = f"{tid_str} | {quality.level.value} ({q_score:.2f})"
                    if not quality.is_usable:
                        q_str += " [REJECT]"
                else:
                    q_str = f"{tid_str} ({obs.confidence:.2f})"

                # Background badge
                (tw, th), _ = cv2.getTextSize(q_str, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                by1 = max(0, y1 - th - 6)
                by2 = max(th + 6, y1)
                cv2.rectangle(canvas, (x1, by1), (x1 + tw + 6, by2), (30, 30, 30), -1)
                cv2.rectangle(canvas, (x1, by1), (x1 + tw + 6, by2), color, 1)
                cv2.putText(
                    canvas,
                    q_str,
                    (x1 + 3, by2 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            # 4. Pose, Size, Brightness & Sharpness info below box
            if self.draw_pose_info and quality is not None:
                fw = x2 - x1
                fh = y2 - y1
                p_str = f"Sz:{fw}x{fh} Y:{quality.yaw:+.0f} P:{quality.pitch:+.0f} | Sh:{quality.sharpness:.0f} Br:{quality.brightness:.0f}"
                cv2.putText(
                    canvas,
                    p_str,
                    (x1, y2 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (220, 220, 220),
                    1,
                    cv2.LINE_AA,
                )
                if not quality.is_usable and hasattr(quality, "flags") and quality.flags:
                    flag_line = "Flags: " + ", ".join(quality.flags[:2])
                    cv2.putText(
                        canvas,
                        flag_line,
                        (x1, y2 + 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.36,
                        (0, 140, 255),
                        1,
                        cv2.LINE_AA,
                    )

        return canvas
