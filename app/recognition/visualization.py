"""Visualization utilities for Phase 7 Face Recognition.

Renders identity cards, candidate matches, recognition confidence,
and security gating status over faces and tracks.
"""

from __future__ import annotations

from typing import Optional, Sequence
import cv2
import numpy as np

from app.core.contracts import FaceDetection, RecognitionResult, Track
from app.core.types import RecognitionState


class RecognitionVisualizer:
    """Renders Phase 7 biometric recognition overlays."""

    _STATE_COLORS: dict[RecognitionState, tuple[int, int, int]] = {
        RecognitionState.IDENTIFIED: (0, 200, 0),        # Vibrant Green (BGR)
        RecognitionState.CANDIDATE: (220, 180, 50),     # Soft Cyan/Blue
        RecognitionState.AMBIGUOUS: (0, 215, 255),      # Gold / Amber
        RecognitionState.UNKNOWN: (0, 140, 255),        # Orange
        RecognitionState.INSUFFICIENT_QUALITY: (140, 140, 140),  # Gray
        RecognitionState.SKIPPED: (100, 100, 100),      # Dark Gray
        RecognitionState.SPOOF_BLOCKED: (0, 0, 230),    # Bright Red
    }

    def __init__(self, font_scale: float = 0.45, line_thickness: int = 1) -> None:
        self.font_scale = font_scale
        self.line_thickness = line_thickness

    def render(
        self,
        image: np.ndarray,
        faces: Sequence[FaceDetection],
        recognition_results: Sequence[RecognitionResult],
        tracks: Optional[Sequence[Track]] = None,
    ) -> np.ndarray:
        """Render recognition tags above face bounding boxes.

        Args:
            image: Source BGR image.
            faces: Detected faces in the frame.
            recognition_results: Recognition results aligned with faces or tracks.
            tracks: Optional tracking objects.

        Returns:
            Annotated BGR image copy.
        """
        if not recognition_results or not faces:
            return image

        canvas = image.copy()

        # Map results by track_id or index
        rec_by_tid: dict[int, RecognitionResult] = {}
        rec_by_idx: dict[int, RecognitionResult] = {}
        for idx, rec in enumerate(recognition_results):
            if rec.track_id is not None:
                rec_by_tid[int(rec.track_id)] = rec
            rec_by_idx[idx] = rec

        for idx, face in enumerate(faces):
            rec: Optional[RecognitionResult] = None
            if face.track_id is not None and int(face.track_id) in rec_by_tid:
                rec = rec_by_tid[int(face.track_id)]
            elif idx in rec_by_idx:
                rec = rec_by_idx[idx]

            if rec is None:
                continue

            self._draw_recognition_tag(canvas, face, rec)

        return canvas

    def _draw_recognition_tag(
        self,
        canvas: np.ndarray,
        face: FaceDetection,
        rec: RecognitionResult,
    ) -> None:
        """Draw an identity label pill above or below the face bbox."""
        color = self._STATE_COLORS.get(rec.state, (200, 200, 200))
        label = self._format_label(rec)

        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), baseline = cv2.getTextSize(label, font, self.font_scale, self.line_thickness)

        x1 = int(face.bbox.x1)
        y1 = int(face.bbox.y1)
        y_tag = max(y1 - 6, th + baseline + 6)
        x_tag = max(x1, 2)

        # Draw semi-transparent background for label
        bg_x2 = min(x_tag + tw + 8, canvas.shape[1] - 2)
        bg_y1 = max(y_tag - th - 4, 2)
        bg_y2 = min(y_tag + baseline + 2, canvas.shape[0] - 2)

        sub_img = canvas[bg_y1:bg_y2, x_tag:bg_x2]
        if sub_img.shape[0] > 0 and sub_img.shape[1] > 0:
            overlay = np.full_like(sub_img, (20, 20, 20))
            cv2.addWeighted(overlay, 0.75, sub_img, 0.25, 0, sub_img)

        # Draw border
        cv2.rectangle(canvas, (x_tag, bg_y1), (bg_x2, bg_y2), color, 1)

        # Draw text
        cv2.putText(
            canvas,
            label,
            (x_tag + 4, y_tag),
            font,
            self.font_scale,
            color,
            self.line_thickness,
            cv2.LINE_AA,
        )

    def _format_label(self, rec: RecognitionResult) -> str:
        """Format human-readable label based on recognition state."""
        if rec.state == RecognitionState.IDENTIFIED:
            sid = rec.student_id or "STUDENT"
            sim_pct = int(rec.similarity * 100)
            return f"ID: {sid} ({sim_pct}%) [CONFIRMED]"

        elif rec.state == RecognitionState.CANDIDATE:
            sid = rec.student_id or "CANDIDATE"
            sim_pct = int(rec.similarity * 100)
            return f"VERIFYING: {sid} ({sim_pct}%)"

        elif rec.state == RecognitionState.AMBIGUOUS:
            cands = rec.candidates
            if len(cands) >= 2:
                return f"AMBIGUOUS: {cands[0].student_id} vs {cands[1].student_id}"
            return "AMBIGUOUS MATCH"

        elif rec.state == RecognitionState.SPOOF_BLOCKED:
            return "BLOCKED: SPOOF DETECTED"

        elif rec.state == RecognitionState.UNKNOWN:
            return "UNKNOWN"

        elif rec.state == RecognitionState.INSUFFICIENT_QUALITY:
            return "QUALITY LOW (RECOG SKIPPED)"

        return rec.state.value.upper()
