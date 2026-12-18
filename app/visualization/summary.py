"""Classroom summary panel renderer.

Draws a compact horizontal bar at the bottom of the frame showing:
  - Present / Verifying / Not Live counts
  - [TAKE ATTENDANCE] button area
  - One-click collection progress (when active)
"""

from __future__ import annotations

import cv2
import numpy as np

from app.visualization.types import ClassSummary, FrameRenderContext


_PANEL_H = 52
_BG = (18, 20, 26)
_WHITE = (240, 245, 250)
_GREEN = (60, 220, 80)
_RED = (50, 50, 230)
_AMBER = (40, 190, 255)
_GRAY = (130, 135, 145)
_BLUE_ACCENT = (220, 160, 60)   # Button color (BGR blue-ish)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_summary(
    canvas: np.ndarray,
    ctx: FrameRenderContext,
    header_h: int = 48,
) -> np.ndarray:
    """Draw the bottom summary bar onto *canvas*.

    Args:
        canvas:   BGR image (modified in-place).
        ctx:      Frame render context.
        header_h: Pixels reserved by the header (to avoid overlap).

    Returns:
        Modified canvas.
    """
    h, w = canvas.shape[:2]
    ph = min(_PANEL_H, h // 10)
    y1 = h - ph
    y2 = h

    if y1 <= header_h:
        return canvas  # Frame too small — skip

    # Background
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, y1), (w, y2), _BG, -1)
    cv2.addWeighted(overlay, 0.88, canvas, 0.12, 0, canvas)
    cv2.line(canvas, (0, y1), (w, y1), (40, 44, 55), 2)

    summary = ctx.summary

    if summary is None:
        return canvas

    mid_y = y1 + ph // 2 + 6

    # --- Stats section (left / center) ---
    stats = [
        (f"Present: {summary.present}",   _GREEN),
        (f"Verifying: {summary.verifying}", _AMBER),
        (f"Not Live: {summary.not_live}",  _RED),
        (f"Unknown: {summary.unknown_identity}", _GRAY),
        (f"Total: {summary.total}",        _WHITE),
    ]

    x_cursor = 16
    for label, color in stats:
        cv2.putText(canvas, label, (x_cursor, mid_y), _FONT, 0.44, color, 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(label, _FONT, 0.44, 1)
        x_cursor += tw + 26
        # Separator
        if x_cursor < w - 220:
            cv2.line(canvas, (x_cursor - 14, y1 + 12), (x_cursor - 14, y2 - 12), (50, 55, 65), 1)

    # Mode label (right of stats)
    mode_txt = f"Mode: {summary.mode}"
    (mtw, _), _ = cv2.getTextSize(mode_txt, _FONT, 0.40, 1)
    cv2.putText(canvas, mode_txt, (x_cursor + 4, mid_y), _FONT, 0.40, _GRAY, 1, cv2.LINE_AA)

    # --- One-click attendance state ---
    btn_w, btn_h = 190, ph - 10
    btn_x1 = w - btn_w - 12
    btn_y1 = y1 + 5
    btn_x2 = w - 12
    btn_y2 = y1 + btn_h + 5

    if summary.taking_attendance:
        # Progress state
        pct = min(1.0, summary.attendance_elapsed_s / max(1.0, summary.attendance_target_s))
        # Progress bar background
        cv2.rectangle(canvas, (btn_x1, btn_y1), (btn_x2, btn_y2), (30, 34, 44), -1)
        cv2.rectangle(canvas, (btn_x1, btn_y1), (btn_x2, btn_y2), _AMBER, 1)
        # Fill
        fill_x2 = btn_x1 + int((btn_x2 - btn_x1) * pct)
        if fill_x2 > btn_x1:
            cv2.rectangle(canvas, (btn_x1, btn_y1), (fill_x2, btn_y2), (30, 140, 200), -1)
        # Label
        att_txt = f"TAKING ATT... {summary.attendance_elapsed_s:.1f}s"
        (atw, _), _ = cv2.getTextSize(att_txt, _FONT, 0.36, 1)
        cv2.putText(
            canvas, att_txt,
            (btn_x1 + (btn_w - atw) // 2, btn_y1 + (btn_h + 6) // 2),
            _FONT, 0.36, _WHITE, 1, cv2.LINE_AA,
        )
    else:
        # Idle button
        cv2.rectangle(canvas, (btn_x1, btn_y1), (btn_x2, btn_y2), _BLUE_ACCENT, -1)
        cv2.rectangle(canvas, (btn_x1, btn_y1), (btn_x2, btn_y2), _WHITE, 1)
        btn_label = "TAKE ATTENDANCE"
        (blw, _), _ = cv2.getTextSize(btn_label, _FONT, 0.40, 1)
        cv2.putText(
            canvas, btn_label,
            (btn_x1 + (btn_w - blw) // 2, btn_y1 + (btn_h + 6) // 2),
            _FONT, 0.40, (10, 10, 10), 1, cv2.LINE_AA,
        )

    # Key hint
    hint = "Press [A] to take attendance  |  [D] toggle mode  |  [Q] quit"
    (htw, _), _ = cv2.getTextSize(hint, _FONT, 0.32, 1)
    cv2.putText(canvas, hint, (w // 2 - htw // 2, y2 - 4), _FONT, 0.32, (70, 75, 90), 1, cv2.LINE_AA)

    return canvas


def summary_height() -> int:
    """Return the reserved summary panel height in pixels."""
    return _PANEL_H
