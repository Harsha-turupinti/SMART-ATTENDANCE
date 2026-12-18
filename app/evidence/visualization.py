"""Phase 8 Evidence Fusion — Visualization and HUD Overlays.

Renders high-visibility security decision badges, multi-modal evidence breakdown,
and temporal observation metrics on live camera frames.
"""

from __future__ import annotations

from typing import Optional, Sequence
import cv2
import numpy as np

from app.core.contracts import BoundingBox, Evidence, PersonTrack, Track
from app.core.types import EvidenceOverallState


class EvidenceVisualizer:
    """Renders Phase 8 Biometric Evidence Fusion HUD overlays."""

    _STATE_COLORS: dict[EvidenceOverallState, tuple[int, int, int]] = {
        EvidenceOverallState.IDENTITY_VERIFIED: (0, 200, 0),        # Vibrant Green (BGR)
        EvidenceOverallState.VERIFYING: (220, 180, 50),             # Cyan / Sky Blue
        EvidenceOverallState.AMBIGUOUS: (0, 215, 255),             # Gold / Amber
        EvidenceOverallState.UNKNOWN: (0, 140, 255),               # Orange
        EvidenceOverallState.INSUFFICIENT_EVIDENCE: (140, 140, 140), # Slate Gray
        EvidenceOverallState.SPOOF_BLOCKED: (0, 0, 230),           # Bright Crimson Red
        EvidenceOverallState.CONFLICT: (200, 50, 200),             # Magenta / Purple
        EvidenceOverallState.ERROR: (0, 0, 160),                   # Dark Burgundy
    }

    def __init__(
        self,
        font_scale: float = 0.45,
        line_thickness: int = 1,
        show_metrics: bool = True,
    ) -> None:
        self.font_scale = font_scale
        self.line_thickness = line_thickness
        self.show_metrics = show_metrics

    def render(
        self,
        image: np.ndarray,
        evidences: Sequence[Evidence],
        tracks: Optional[Sequence[Track | PersonTrack]] = None,
    ) -> np.ndarray:
        """Draw biometric evidence badges and bounding boxes on image.

        Args:
            image: Source BGR frame.
            evidences: Computed Evidence results for the frame.
            tracks: Active tracks matching the evidence list.

        Returns:
            Annotated BGR image copy.
        """
        if not evidences or image is None or image.size == 0:
            return image

        canvas = image.copy()
        track_bboxes: dict[int, BoundingBox] = {}

        if tracks:
            for t in tracks:
                tid = getattr(t, "track_id", None)
                bbox = getattr(t, "bbox", None)
                if tid is not None and bbox is not None:
                    track_bboxes[int(tid)] = bbox

        for ev in evidences:
            tid = int(ev.track_id)
            bbox = track_bboxes.get(tid)
            if bbox is not None:
                self._draw_evidence_overlay(canvas, ev, bbox)

        return canvas

    def _draw_evidence_overlay(
        self,
        canvas: np.ndarray,
        ev: Evidence,
        bbox: BoundingBox,
    ) -> None:
        """Render multi-tiered badge on top of track bounding box."""
        color = self._STATE_COLORS.get(ev.overall_state, (160, 160, 160))
        x1, y1 = int(bbox.x1), int(bbox.y1)
        x2, y2 = int(bbox.x2), int(bbox.y2)

        # Draw track bounding box with state color
        box_thickness = 2 if ev.overall_state == EvidenceOverallState.IDENTITY_VERIFIED else 1
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thickness)

        # Format header text
        header_text = self._format_header(ev)
        font = cv2.FONT_HERSHEY_SIMPLEX

        (tw, th), baseline = cv2.getTextSize(header_text, font, self.font_scale, self.line_thickness)
        pad = 4

        # Compute metric text if enabled
        sub_text = self._format_subtext(ev) if self.show_metrics else ""
        sub_tw, sub_th = (0, 0)
        if sub_text:
            (sub_tw, sub_th), _ = cv2.getTextSize(sub_text, font, self.font_scale * 0.85, 1)

        total_w = max(tw, sub_tw) + pad * 2
        total_h = th + pad * 2 + (sub_th + pad if sub_text else 0)

        # Anchor tag directly above the box
        tag_y2 = max(y1 - 2, total_h)
        tag_y1 = tag_y2 - total_h
        tag_x1 = max(x1, 0)
        tag_x2 = min(tag_x1 + total_w, canvas.shape[1] - 1)

        # Semi-transparent dark background
        sub_img = canvas[tag_y1:tag_y2, tag_x1:tag_x2]
        if sub_img.size > 0:
            rect = np.full(sub_img.shape, 20, dtype=np.uint8)
            cv2.addWeighted(rect, 0.75, sub_img, 0.25, 0, sub_img)

        # Header bar indicator
        cv2.rectangle(canvas, (tag_x1, tag_y1), (tag_x1 + 3, tag_y2), color, -1)

        # Render Header text
        text_y = tag_y1 + th + pad - 1
        cv2.putText(
            canvas,
            header_text,
            (tag_x1 + pad + 3, text_y),
            font,
            self.font_scale,
            color,
            self.line_thickness,
            cv2.LINE_AA,
        )

        # Render Sub-metric text
        if sub_text:
            sub_y = text_y + sub_th + pad
            cv2.putText(
                canvas,
                sub_text,
                (tag_x1 + pad + 3, sub_y),
                font,
                self.font_scale * 0.85,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

    def _format_header(self, ev: Evidence) -> str:
        """Format headline badge text."""
        state = ev.overall_state
        id_str = f"[{ev.student_id}]" if ev.student_id else ""
        name_str = f" {ev.student_name}" if ev.student_name else ""
        score_pct = int(ev.overall_score * 100)

        if state == EvidenceOverallState.IDENTITY_VERIFIED:
            return f"VERIFIED: {id_str}{name_str} ({score_pct}%)"
        if state == EvidenceOverallState.VERIFYING:
            return f"VERIFYING: {id_str}{name_str} ({ev.evidence_count} obs)"
        if state == EvidenceOverallState.SPOOF_BLOCKED:
            return "SPOOF BLOCKED (Attack Veto)"
        if state == EvidenceOverallState.CONFLICT:
            return "CONFLICT: PAD != Temporal"
        if state == EvidenceOverallState.AMBIGUOUS:
            return f"AMBIGUOUS (Margin: {ev.identity_margin:.2f})"
        if state == EvidenceOverallState.UNKNOWN:
            return "UNKNOWN FACE (Live Human)"
        if state == EvidenceOverallState.INSUFFICIENT_EVIDENCE:
            return f"EVALUATING ({ev.evidence_count} obs)"
        return f"{state.value.upper()}"

    def _format_subtext(self, ev: Evidence) -> str:
        """Format secondary diagnostic metrics line."""
        sim = f"Sim:{int(ev.identity_similarity * 100)}%"
        pad = f"PAD:{int(ev.passive_pad_score * 100)}%"
        q = f"Q:{int(ev.quality_score * 100)}%"
        win = f"{ev.evidence_window_seconds:.1f}s"
        return f"{sim} | {pad} | {q} | {win}"
