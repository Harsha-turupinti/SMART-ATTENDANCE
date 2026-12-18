"""Main classroom demo renderer.

Orchestrates drawing of all visual elements per frame:
  1. Person bounding boxes
  2. Face bounding boxes
  3. Student label blocks (via LabelPlacementEngine)
  4. Header bar
  5. Classroom summary bar
  6. Debug panel (Debug Mode only)

This module contains NO AI logic.  It only reads StudentOverlay objects
produced by PipelineResultAdapter.
"""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from app.visualization.header import draw_header, header_height
from app.visualization.layout import LabelPlacementEngine
from app.visualization.summary import draw_summary, summary_height
from app.visualization.types import (
    COLOR_FACE_BOX,
    COLOR_LIVE,
    COLOR_NOT_LIVE,
    COLOR_VERIFYING,
    AttendanceLabel,
    ClassSummary,
    DebugInfo,
    FrameRenderContext,
    LivenessLabel,
    StudentOverlay,
)


_FONT       = cv2.FONT_HERSHEY_SIMPLEX
_FONT_BOLD  = cv2.FONT_HERSHEY_DUPLEX
_WHITE      = (240, 245, 250)
_BLACK      = (10, 10, 12)
_GRAY       = (130, 135, 145)
_DARK_BG    = (18, 20, 26)
_HEADER_H   = header_height()
_SUMMARY_H  = summary_height()

# Liveness indicator character (filled dot / half-dot)
_DOT_LIVE      = "●"
_DOT_NOT_LIVE  = "●"
_DOT_VERIFYING = "◐"


class ClassroomDemoRenderer:
    """Professional classroom AI demo renderer.

    Usage::

        renderer = ClassroomDemoRenderer(mode="DEMO")
        canvas = renderer.render(frame_bgr, overlays, summary, camera_live=True)
        cv2.imshow("Smart Attendance", canvas)
    """

    def __init__(self, mode: str = "DEMO") -> None:
        """
        Args:
            mode: "DEMO" (clean professor view) or "DEBUG" (detailed dev view).
        """
        self.mode = mode.upper()
        self._layout = LabelPlacementEngine()
        self._last_render_mono = time.monotonic()
        self._display_fps: float = 0.0
        self._frame_count: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render(
        self,
        frame_bgr: np.ndarray,
        overlays: list[StudentOverlay],
        summary: Optional[ClassSummary] = None,
        camera_live: bool = True,
    ) -> np.ndarray:
        """Render a complete annotated frame.

        Args:
            frame_bgr:   Source BGR frame (will be copied — not modified).
            overlays:    Per-student overlay data from PipelineResultAdapter.
            summary:     Class-level summary for the summary bar.
            camera_live: Whether the camera is live (for header indicator).

        Returns:
            Annotated BGR image ready for cv2.imshow().
        """
        # Update display FPS
        now = time.monotonic()
        dt = now - self._last_render_mono
        if dt > 0:
            fps = 1.0 / dt
            self._display_fps = 0.9 * self._display_fps + 0.1 * fps if self._display_fps > 0 else fps
        self._last_render_mono = now
        self._frame_count += 1

        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        # Assign label positions
        label_w = 210 if self.mode == "DEMO" else 230
        label_h = 140 if self.mode == "DEMO" else 58
        self._layout.assign(overlays, w, h, label_width=label_w, label_height=label_h)

        # 1. Person boxes
        for ov in overlays:
            if ov.person_bbox:
                self._draw_person_box(canvas, ov)

        # 2. Face boxes
        for ov in overlays:
            if ov.face_bbox:
                self._draw_face_box(canvas, ov)

        # 3. Student label cards
        for ov in overlays:
            if self.mode == "DEBUG" and ov.debug_info:
                self._draw_debug_card(canvas, ov, w, h)
            else:
                self._draw_demo_label(canvas, ov, w, h)

        # 4. Header bar
        ctx = FrameRenderContext(
            image_bgr=canvas,
            overlays=overlays,
            summary=summary,
            frame_width=w,
            frame_height=h,
            display_fps=self._display_fps,
            camera_live=camera_live,
            mode=self.mode,
        )
        canvas = draw_header(canvas, ctx)

        # 5. Summary bar
        canvas = draw_summary(canvas, ctx, header_h=_HEADER_H)

        return canvas

    def toggle_mode(self) -> None:
        """Toggle between DEMO and DEBUG mode."""
        self.mode = "DEBUG" if self.mode == "DEMO" else "DEMO"

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    def _draw_person_box(self, canvas: np.ndarray, ov: StudentOverlay) -> None:
        x1, y1, x2, y2 = ov.person_bbox
        color = ov.person_box_color
        # Thin outer box (1-2px)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        # Corner accents for a cleaner look
        corner_len = max(8, min(16, (x2 - x1) // 6))
        thickness = 2
        # Top-left
        cv2.line(canvas, (x1, y1), (x1 + corner_len, y1), color, thickness, cv2.LINE_AA)
        cv2.line(canvas, (x1, y1), (x1, y1 + corner_len), color, thickness, cv2.LINE_AA)
        # Top-right
        cv2.line(canvas, (x2, y1), (x2 - corner_len, y1), color, thickness, cv2.LINE_AA)
        cv2.line(canvas, (x2, y1), (x2, y1 + corner_len), color, thickness, cv2.LINE_AA)
        # Bottom-left
        cv2.line(canvas, (x1, y2), (x1 + corner_len, y2), color, thickness, cv2.LINE_AA)
        cv2.line(canvas, (x1, y2), (x1, y2 - corner_len), color, thickness, cv2.LINE_AA)
        # Bottom-right
        cv2.line(canvas, (x2, y2), (x2 - corner_len, y2), color, thickness, cv2.LINE_AA)
        cv2.line(canvas, (x2, y2), (x2, y2 - corner_len), color, thickness, cv2.LINE_AA)

    def _draw_face_box(self, canvas: np.ndarray, ov: StudentOverlay) -> None:
        x1, y1, x2, y2 = ov.face_bbox
        color = ov.face_box_color
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

    def _draw_demo_label(
        self,
        canvas: np.ndarray,
        ov: StudentOverlay,
        frame_w: int,
        frame_h: int,
    ) -> None:
        """Draw the full Demo Mode label block for a student.

        Information hierarchy (8 lines):
            1. Display Name
            2. Identity (KNOWN / UNKNOWN / AMBIGUOUS)
            3. Liveness indicator (● LIVE / ● NOT LIVE / ◐ VERIFYING)
            4. Type (LIVE PERSON / SPOOF / UNCERTAIN / NO FACE)
            5. Attendance (✓ PRESENT / ✕ BLOCKED / VERIFYING)
            6. Live score
            7. Spoof score
            8. Track ID
        """
        anchor = ov.label_anchor
        if anchor is None:
            return

        ax, ay = anchor
        line_h = 17
        pad_x, pad_y = 8, 6
        scale_main = 0.42
        scale_small = 0.36

        # Collect lines: (text, color, font_scale)
        lines: list[tuple[str, tuple[int, int, int], float]] = []

        # Line 1: Display name (bold-ish, brighter)
        name_color = _WHITE if ov.is_identified else _GRAY
        lines.append((ov.display_name, name_color, 0.48))

        # Line 2: Identity label
        id_color = COLOR_LIVE if ov.identity_label == "KNOWN" else _GRAY
        lines.append((ov.identity_label, id_color, scale_main))

        # Line 3: Liveness indicator
        if ov.show_liveness and ov.liveness_label:
            if ov.liveness_label == LivenessLabel.LIVE:
                lv_text = f"{_DOT_LIVE} LIVE"
            elif ov.liveness_label == LivenessLabel.NOT_LIVE:
                lv_text = f"{_DOT_NOT_LIVE} NOT LIVE"
            else:
                lv_text = f"{_DOT_VERIFYING} VERIFYING"
            lines.append((lv_text, ov.liveness_color, scale_main))
        elif not ov.face_detected:
            lines.append(("Face: NOT DETECTED", _GRAY, scale_small))

        # Line 4: Type classification
        type_color = ov.liveness_color
        lines.append((ov.type_label, type_color, scale_main))

        # Line 5: Attendance
        if ov.attendance_label:
            if ov.attendance_label == AttendanceLabel.PRESENT:
                att_prefix = "\u2713 "
            elif ov.attendance_label == AttendanceLabel.BLOCKED:
                att_prefix = "\u2715 "
            else:
                att_prefix = ""
            lines.append((f"{att_prefix}{ov.attendance_label}", ov.attendance_color, scale_main))
        else:
            lines.append(("NOT MARKED", _GRAY, scale_small))

        # Line 6-7: Scores (only when available)
        if ov.live_score is not None:
            lines.append((f"Live: {ov.live_score:.2f}", _GRAY, scale_small))
        if ov.spoof_score is not None:
            lines.append((f"Spoof: {ov.spoof_score:.2f}", _GRAY, scale_small))

        # Line 8: Track ID
        lines.append((f"Track: {ov.track_id}", (100, 105, 115), scale_small))

        # Compute card size
        max_tw = 0
        for txt, _, sc in lines:
            if txt:
                (tw, _), _ = cv2.getTextSize(txt, _FONT, sc, 1)
                max_tw = max(max_tw, tw)

        card_w = max(max_tw + pad_x * 2, 130)  # Minimum width for readability
        card_h = len(lines) * line_h + pad_y * 2

        # Clamp to frame
        ax = max(0, min(ax, frame_w - card_w))
        ay = max(_HEADER_H, min(ay, frame_h - _SUMMARY_H - card_h))

        # Draw semi-transparent card background
        x2c = min(ax + card_w, frame_w)
        y2c = min(ay + card_h, frame_h)
        sub = canvas[ay:y2c, ax:x2c]
        if sub.shape[0] > 0 and sub.shape[1] > 0:
            bg = np.full_like(sub, _DARK_BG)
            cv2.addWeighted(bg, 0.82, sub, 0.18, 0, sub)

        # Card border (color of liveness)
        cv2.rectangle(canvas, (ax, ay), (ax + card_w, ay + card_h), ov.liveness_color, 1, cv2.LINE_AA)

        # Draw each line of text
        cy = ay + pad_y + line_h - 3
        for txt, color, sc in lines:
            if txt:
                cv2.putText(canvas, txt, (ax + pad_x, cy), _FONT, sc, color, 1, cv2.LINE_AA)
            cy += line_h

    def _draw_debug_card(
        self,
        canvas: np.ndarray,
        ov: StudentOverlay,
        frame_w: int,
        frame_h: int,
    ) -> None:
        """Draw the detailed Debug Mode info panel for a student."""
        # Start from the label anchor
        anchor = ov.label_anchor
        ref = ov.person_bbox or ov.face_bbox
        if anchor is None and ref is None:
            return

        ax = (anchor[0] if anchor else ref[0])
        ay = (anchor[1] if anchor else ref[1])

        # Clamp
        card_w = 240
        ax = max(0, min(ax, frame_w - card_w))

        dbg = ov.debug_info
        if dbg is None:
            self._draw_demo_label(canvas, ov, frame_w, frame_h)
            return

        lines: list[tuple[str, tuple[int, int, int]]] = [
            (f"Track #{dbg.track_id}  [{dbg.track_state}]", (200, 200, 100)),
            (f"Age: {dbg.track_age}  Hits: {dbg.track_hits}", _GRAY),
            ("─ Face ─────────────────", (50, 55, 70)),
        ]

        if dbg.face_quality_level:
            lines += [
                (f"Quality: {dbg.face_quality_level.upper()} ({dbg.face_quality_score:.2f})", _WHITE),
                (f"Size: {dbg.face_size:.0f}px²  Blur: {dbg.blur_state}", _GRAY),
                (f"Yaw: {dbg.yaw:+.1f}°  Pitch: {dbg.pitch:+.1f}°", _GRAY),
            ]

        lines.append(("─ Passive PAD ──────────", (50, 55, 70)))
        if dbg.passive_pad_decision:
            pad_color = COLOR_LIVE if "bona" in dbg.passive_pad_decision else COLOR_NOT_LIVE if "attack" in dbg.passive_pad_decision else COLOR_VERIFYING
            lines += [
                (f"Decision: {dbg.passive_pad_decision}", pad_color),
                (f"Live: {dbg.passive_pad_live_score:.3f}  Spoof: {dbg.passive_pad_spoof_score:.3f}", _GRAY),
            ]

        lines.append(("─ Temporal PAD ─────────", (50, 55, 70)))
        if dbg.temporal_state:
            t_color = COLOR_LIVE if dbg.temporal_state == "temporal_live" else COLOR_NOT_LIVE if "spoof" in dbg.temporal_state else COLOR_VERIFYING
            lines += [
                (f"State: {dbg.temporal_state}", t_color),
                (f"L: {dbg.temporal_live_score:.3f}  S: {dbg.temporal_spoof_score:.3f}  N: {dbg.temporal_obs_count}", _GRAY),
            ]

        lines.append(("─ Recognition ──────────", (50, 55, 70)))
        if dbg.recognition_state:
            r_color = COLOR_LIVE if dbg.recognition_state == "identified" else _GRAY
            lines += [
                (f"{dbg.recognition_state.upper()}: {dbg.recognition_student_id or 'Unknown'}", r_color),
                (f"Sim: {dbg.recognition_similarity:.3f}  Margin: {dbg.recognition_margin:.3f}", _GRAY),
            ]

        lines.append(("─ Fusion / Attendance ──", (50, 55, 70)))
        if dbg.evidence_overall_state:
            e_color = COLOR_LIVE if dbg.evidence_overall_state == "identity_verified" else _GRAY
            lines += [
                (f"Evidence: {dbg.evidence_overall_state}", e_color),
                (f"Eligible: {'YES' if dbg.attendance_eligible else 'NO'}  Att: {dbg.student_attendance_state}", _GRAY),
            ]

        # Security state
        sec_color = COLOR_LIVE if dbg.security_state == "live" else COLOR_NOT_LIVE if dbg.security_state == "not_live" else COLOR_VERIFYING
        lines.append((f"Security: {dbg.security_state.upper()}", sec_color))

        line_h = 16
        pad_x, pad_y = 6, 5
        card_h = len(lines) * line_h + pad_y * 2

        ay = max(_HEADER_H, min(ay, frame_h - _SUMMARY_H - card_h))

        # Card background
        sub = canvas[ay:ay + card_h, ax:ax + card_w]
        if sub.shape[0] > 0 and sub.shape[1] > 0:
            bg = np.full_like(sub, (14, 16, 22))
            cv2.addWeighted(bg, 0.88, sub, 0.12, 0, sub)

        cv2.rectangle(canvas, (ax, ay), (ax + card_w, ay + card_h), ov.liveness_color, 1)

        cy = ay + pad_y + line_h - 2
        for txt, color in lines:
            if txt:
                cv2.putText(canvas, txt, (ax + pad_x, cy), _FONT, 0.34, color, 1, cv2.LINE_AA)
            cy += line_h
