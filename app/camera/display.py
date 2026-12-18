"""Modular camera preview window with HUD metrics overlay.

Displays real-time capture metrics (Capture FPS, Display FPS, Frame Age, Dropped
Frames, Frame ID, Timestamp, and Health State) without coupling visualization
logic into the camera provider.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import cv2
import numpy as np

from app.camera.types import CameraMetrics
from app.core.contracts import CameraStatus, Frame
from app.core.types import CameraHealthState

logger = logging.getLogger(__name__)


class CameraPreviewRenderer:
    """Renders camera preview with an informative HUD metrics overlay.

    Handles OpenCV window management, key events ('q', 'Q', ESC to quit),
    and displays real-time health and performance statistics.
    """

    def __init__(
        self,
        window_name: str = "Smart Attendance — Camera Engine Preview",
        show_hud: bool = True,
    ) -> None:
        self._window_name = window_name
        self._show_hud = show_hud
        self._window_created = False
        self._frame_count = 0
        self._last_render_mono = time.monotonic()
        self._display_fps: float = 0.0

    def render(
        self,
        frame: Frame,
        metrics: Optional[CameraMetrics] = None,
        status: Optional[CameraStatus] = None,
    ) -> bool:
        """Render the frame with metrics overlay and poll for keyboard input.

        Args:
            frame: The Frame to display.
            metrics: Optional performance metrics snapshot.
            status: Optional camera health status snapshot.

        Returns:
            True to continue running, False if user pressed 'q', 'Q', or ESC to quit.
        """
        now = time.monotonic()
        elapsed = now - self._last_render_mono
        if elapsed > 0:
            current_render_fps = 1.0 / elapsed
            self._display_fps = 0.9 * self._display_fps + 0.1 * current_render_fps if self._display_fps > 0 else current_render_fps
        self._last_render_mono = now

        # Create a shallow copy of image for rendering overlay
        display_img = frame.image.copy()

        if self._show_hud:
            display_img = self._draw_hud(display_img, frame, metrics, status)

        try:
            cv2.imshow(self._window_name, display_img)
            self._window_created = True
        except Exception as exc:
            logger.warning("cv2.imshow failed (headless environment?): %s", exc)
            return True

        # Wait 1ms for key events and pump OS window message queue
        key = cv2.waitKey(1) & 0xFF
        # 'q' = 113, 'Q' = 81, ESC = 27
        if key in (ord("q"), ord("Q"), 27):
            logger.info("User requested exit via preview window (key=%d)", key)
            return False

        # Check if window was closed by the user clicking the [X] close button
        # Only check after grace period (5 frames) to prevent false-positive exits during window creation
        self._frame_count += 1
        if self._window_created and self._frame_count > 5:
            try:
                prop = cv2.getWindowProperty(self._window_name, cv2.WND_PROP_VISIBLE)
                if prop < 0:
                    logger.info("Preview window closed by user via window manager (prop=%.1f).", prop)
                    return False
            except Exception:
                pass

        return True

    def _draw_hud(
        self,
        img: np.ndarray,
        frame: Frame,
        metrics: Optional[CameraMetrics],
        status: Optional[CameraStatus],
    ) -> np.ndarray:
        """Draw semi-transparent HUD overlay on frame."""
        h, w = img.shape[:2]

        # HUD box geometry
        box_w = min(420, w - 20)
        box_h = 195
        x1, y1 = 10, 10
        x2, y2 = x1 + box_w, y1 + box_h

        # Semi-transparent background
        overlay = img.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 24, 30), -1)
        cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
        cv2.rectangle(img, (x1, y1), (x2, y2), (60, 70, 85), 1)

        # Content preparation
        capture_fps = metrics.capture_fps if metrics else (status.fps if status else 0.0)
        display_fps = self._display_fps
        frame_age_ms = metrics.latest_frame_age_ms if metrics else frame.age_ms
        dropped_frames = metrics.total_frames_dropped if metrics else (status.frames_dropped if status else 0)
        health_state = status.health_state if status else CameraHealthState.STREAMING
        source_id = frame.source_id or (status.source_id if status else "camera")
        res_str = f"{w}x{h}"

        # Status color
        if health_state in (CameraHealthState.STREAMING, CameraHealthState.CONNECTED):
            status_color = (80, 220, 100)  # Green
        elif health_state in (CameraHealthState.INITIALIZING, CameraHealthState.CONNECTING, CameraHealthState.RECONNECTING):
            status_color = (80, 200, 240)  # Yellow/Orange
        else:
            status_color = (60, 60, 240)   # Red

        # Render lines
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.48
        color_white = (230, 235, 240)
        color_cyan = (230, 210, 80)
        thick = 1

        y = y1 + 22
        # Title
        cv2.putText(img, f"CAMERA: {source_id.upper()}", (x1 + 12, y), font, 0.52, (255, 255, 255), 2)
        # Status pill
        status_text = f"[{health_state.value.upper()}]"
        cv2.putText(img, status_text, (x2 - 110, y), font, 0.45, status_color, 2)

        y += 24
        cv2.putText(img, f"Resolution:   {res_str}", (x1 + 12, y), font, scale, color_white, thick)

        y += 22
        cv2.putText(img, f"Capture FPS:  {capture_fps:.1f} fps", (x1 + 12, y), font, scale, color_cyan, thick)

        y += 22
        cv2.putText(img, f"Display FPS:  {display_fps:.1f} fps", (x1 + 12, y), font, scale, color_cyan, thick)

        y += 22
        cv2.putText(img, f"Frame Age:    {frame_age_ms:.1f} ms", (x1 + 12, y), font, scale, color_white, thick)

        y += 22
        cv2.putText(img, f"Dropped:      {dropped_frames} frames", (x1 + 12, y), font, scale, color_white, thick)

        y += 22
        time_str = frame.timestamp.strftime("%H:%M:%S.%f")[:-3] if frame.timestamp else "N/A"
        cv2.putText(img, f"Frame ID:     #{frame.sequence_number} ({time_str} UTC)", (x1 + 12, y), font, 0.40, (180, 190, 200), thick)

        y += 24
        cv2.putText(img, "Press 'Q' or ESC to quit", (x1 + 12, y), font, 0.40, (140, 150, 165), thick)

        return img

    def close(self) -> None:
        """Destroy OpenCV window."""
        if self._window_created:
            try:
                cv2.destroyWindow(self._window_name)
            except Exception:
                pass
            self._window_created = False
