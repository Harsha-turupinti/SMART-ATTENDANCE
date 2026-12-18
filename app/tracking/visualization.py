"""Tracking visualization overlay for debugging and inspection.

Renders persistent Track IDs, bounding boxes with state-specific colors,
observation mode (OBSERVED vs PREDICTED), and tracking HUD stats.
CRITICAL: Displays vision-system Track IDs only — NEVER student names.
"""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np

from app.core.contracts import Frame, PersonTrack, TrackingResult
from app.core.types import DetectionSecurityState, ObservationType, TrackId, TrackState
from app.tracking.metrics import TrackingMetrics


class TrackingVisualizer:
    """Visualizer for rendering multi-object tracking annotations on video frames."""

    # BGR color palette
    COLOR_CONFIRMED = (0, 220, 0)       # Green
    COLOR_TENTATIVE = (0, 220, 255)     # Yellow
    COLOR_LOST = (128, 128, 128)        # Gray
    COLOR_DEFAULT = (255, 128, 0)       # Blue-Orange
    COLOR_TEXT = (255, 255, 255)        # White
    COLOR_BG = (20, 20, 20)             # Dark background for badges

    def __init__(self, mode: str = "debug") -> None:
        """Initialize visualizer.

        Args:
            mode: 'debug' (full HUD + details), 'minimal' (boxes + IDs only), 'off'.
        """
        self.mode = mode.lower()

    def render(
        self,
        frame: Frame,
        tracks: list[PersonTrack],
        metrics: Optional[TrackingMetrics] = None,
        security_statuses: Optional[list[Any] | dict[Any, Any]] = None,
    ) -> np.ndarray:
        """Draw tracking annotations onto a copy of the frame image.

        Args:
            frame: Input Frame.
            tracks: List of PersonTrack objects.
            metrics: Optional TrackingMetrics for HUD.
            security_statuses: Optional per-detection security statuses for LIVE/NOT LIVE tags.

        Returns:
            Annotated BGR image array.
        """
        if self.mode == "off" or frame.image is None or frame.image.size == 0:
            return frame.image

        annotated = frame.image.copy()

        sec_map = {}
        if security_statuses is not None:
            if isinstance(security_statuses, dict):
                sec_map = security_statuses
            else:
                for s in security_statuses:
                    tid = getattr(s, "track_id", None)
                    if tid is not None:
                        sec_map[tid] = s

        for track in tracks:
            sec_status = sec_map.get(track.track_id)
            self._draw_track(annotated, track, sec_status)

        if self.mode == "debug":
            self._draw_hud(annotated, tracks, metrics)

        return annotated

    def _get_color(self, track: PersonTrack) -> tuple[int, int, int]:
        if track.track_state == TrackState.CONFIRMED:
            return self.COLOR_CONFIRMED
        elif track.track_state == TrackState.TENTATIVE:
            return self.COLOR_TENTATIVE
        elif track.track_state == TrackState.LOST:
            return self.COLOR_LOST
        return self.COLOR_DEFAULT

    def _draw_track(
        self,
        image: np.ndarray,
        track: PersonTrack,
        sec_status: Optional[Any] = None,
    ) -> None:
        color = self._get_color(track)
        text_color = (0, 0, 0)
        label_status = None

        if sec_status is not None:
            sec_state = getattr(sec_status, "security_state", None)
            if sec_state == DetectionSecurityState.LIVE:
                color = (0, 200, 0)       # Bright Green
                label_status = "LIVE"
                text_color = (255, 255, 255)
            elif sec_state == DetectionSecurityState.NOT_LIVE:
                color = (0, 0, 230)       # Bright Red
                label_status = "NOT LIVE"
                text_color = (255, 255, 255)
            elif sec_state == DetectionSecurityState.UNCERTAIN:
                color = (0, 215, 255)     # Gold
                label_status = "UNCERTAIN"
                text_color = (0, 0, 0)
            elif sec_state == DetectionSecurityState.NO_FACE:
                color = (128, 128, 128)   # Gray
                label_status = "NO FACE"
                text_color = (255, 255, 255)
            elif sec_state == DetectionSecurityState.QUALITY_INSUFFICIENT:
                color = (0, 140, 255)     # Orange
                label_status = "LOW QUALITY"
                text_color = (255, 255, 255)
            elif sec_state == DetectionSecurityState.PAD_ERROR:
                color = (180, 0, 180)     # Purple
                label_status = "PAD ERROR"
                text_color = (255, 255, 255)

        b = track.bbox
        x1, y1 = int(b.x1), int(b.y1)
        x2, y2 = int(b.x2), int(b.y2)

        # Draw bounding box (dashed look for PREDICTED / LOST if coasting)
        thickness = 2
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

        # Draw label badge with explicit LIVE / NOT LIVE status if available
        if label_status:
            label = f"Track #{track.track_id} | {label_status} | {track.confidence:.2f}"
        else:
            obs_tag = "DET" if track.observation_type == ObservationType.DETECTED else "PRED"
            label = f"Track #{track.track_id} | {track.confidence:.2f} | {obs_tag}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1

        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
        badge_y1 = max(0, y1 - th - baseline - 4)
        badge_y2 = y1
        badge_x2 = min(image.shape[1], x1 + tw + 8)

        cv2.rectangle(image, (x1, badge_y1), (badge_x2, badge_y2), color, -1)
        cv2.putText(
            image,
            label,
            (x1 + 4, y1 - baseline - 2),
            font,
            font_scale,
            text_color,
            font_thickness,
            lineType=cv2.LINE_AA,
        )

        # Draw optional velocity vector if moving
        if self.mode == "debug":
            vx, vy = track.velocity
            if abs(vx) > 0.5 or abs(vy) > 0.5:
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                end_x = int(cx + vx * 3.0)
                end_y = int(cy + vy * 3.0)
                cv2.arrowedLine(image, (cx, cy), (end_x, end_y), color, 2, tipLength=0.3)

    def _draw_hud(
        self,
        image: np.ndarray,
        tracks: list[PersonTrack],
        metrics: Optional[TrackingMetrics],
    ) -> None:
        conf_count = sum(1 for t in tracks if t.track_state == TrackState.CONFIRMED)
        tent_count = sum(1 for t in tracks if t.track_state == TrackState.TENTATIVE)
        lost_count = sum(1 for t in tracks if t.track_state == TrackState.LOST)

        fps_text = f"FPS: {metrics.tracking_fps:.1f} | Latency: {metrics.avg_update_ms:.1f}ms" if metrics else ""
        hud_text = f"Tracks: {len(tracks)} (Conf: {conf_count}, Tent: {tent_count}, Lost: {lost_count})  {fps_text}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.rectangle(image, (10, 10), (min(image.shape[1] - 10, 600), 40), (0, 0, 0), -1)
        cv2.putText(
            image,
            hud_text,
            (16, 32),
            font,
            0.5,
            (0, 255, 255),
            1,
            lineType=cv2.LINE_AA,
        )
