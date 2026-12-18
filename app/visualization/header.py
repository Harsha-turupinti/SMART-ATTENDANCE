"""Top header bar renderer for the classroom demo UI.

Draws a professional header strip at the top of the frame containing:
  - Application title
  - Current mode (DEMO / DEBUG)
  - Camera live indicator
  - Active student count
"""

from __future__ import annotations

import cv2
import numpy as np

from app.visualization.types import ClassSummary, FrameRenderContext


_HEADER_H = 48            # Height of header bar in pixels
_HEADER_BG = (18, 20, 26) # Very dark navy
_ACCENT = (90, 185, 255)  # Amber-ish accent (BGR)
_WHITE = (240, 245, 250)
_GREEN = (60, 220, 80)
_RED = (50, 50, 230)
_GRAY = (130, 135, 145)

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_header(
    canvas: np.ndarray,
    ctx: FrameRenderContext,
) -> np.ndarray:
    """Draw the top header bar onto *canvas* and return it.

    Args:
        canvas: BGR image to draw on (modified in-place for performance).
        ctx:    Frame render context.

    Returns:
        Modified canvas.
    """
    h, w = canvas.shape[:2]
    hh = min(_HEADER_H, h // 8)

    # Semi-transparent dark background
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, hh), _HEADER_BG, -1)
    cv2.addWeighted(overlay, 0.88, canvas, 0.12, 0, canvas)

    # Bottom border line
    cv2.line(canvas, (0, hh), (w, hh), (40, 44, 55), 2)

    # --- Left: Title + mode badge ---
    title = "SMART CLASSROOM ATTENDANCE"
    cv2.putText(canvas, title, (14, hh - 16), _FONT, 0.52, _WHITE, 1, cv2.LINE_AA)

    mode_text = f"  {ctx.mode} MODE"
    mode_color = (100, 215, 255) if ctx.mode == "DEBUG" else (160, 220, 100)
    (tw, _), _ = cv2.getTextSize(mode_text, _FONT, 0.40, 1)
    cv2.putText(canvas, mode_text, (14, hh - 4), _FONT, 0.40, mode_color, 1, cv2.LINE_AA)

    # --- Right: Camera indicator + student count ---
    summary = ctx.summary

    # Camera status dot + text
    cam_color = _GREEN if ctx.camera_live else _RED
    cam_text = "CAMERA LIVE" if ctx.camera_live else "CAMERA OFFLINE"
    (ctw, _), _ = cv2.getTextSize(cam_text, _FONT, 0.45, 1)
    cx = w - ctw - 28
    cy = hh // 2 - 2
    cv2.circle(canvas, (cx - 8, cy), 5, cam_color, -1, cv2.LINE_AA)
    cv2.putText(canvas, cam_text, (cx, cy + 5), _FONT, 0.45, cam_color, 1, cv2.LINE_AA)

    # Student count
    student_count = summary.total if summary else 0
    count_text = f"Students: {student_count}"
    (stw, _), _ = cv2.getTextSize(count_text, _FONT, 0.42, 1)
    cv2.putText(canvas, count_text, (w - stw - 14, hh - 4), _FONT, 0.42, _GRAY, 1, cv2.LINE_AA)

    # FPS (small, right side, top)
    if ctx.display_fps > 0:
        fps_text = f"FPS: {ctx.display_fps:.0f}"
        (ftw, _), _ = cv2.getTextSize(fps_text, _FONT, 0.36, 1)
        cv2.putText(canvas, fps_text, (w - ftw - 100, hh - 16), _FONT, 0.36, _GRAY, 1, cv2.LINE_AA)

    return canvas


def header_height() -> int:
    """Return the reserved header height in pixels."""
    return _HEADER_H
