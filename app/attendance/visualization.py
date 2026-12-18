"""Phase 9 Attendance Engine — Visualization and HUD Overlays.

Renders attendance status pills, verification progression, and temporal states
over detected tracks and faces.
"""

from __future__ import annotations

from typing import Optional, Sequence
import cv2
import numpy as np

from app.core.contracts import BoundingBox, PersonTrack, Track
from app.core.types import StudentAttendanceState
from app.attendance.record import StudentSessionRecord


class AttendanceVisualizer:
    """Renders Phase 9 Attendance Engine overlays."""

    _STATE_COLORS: dict[StudentAttendanceState, tuple[int, int, int]] = {
        StudentAttendanceState.PRESENT: (0, 200, 0),                    # Emerald Green (BGR)
        StudentAttendanceState.TEMPORARILY_UNOBSERVED: (0, 165, 255),  # Orange / Amber
        StudentAttendanceState.VERIFYING: (220, 180, 50),               # Cyan
        StudentAttendanceState.CANDIDATE: (200, 200, 50),               # Soft Yellow/Cyan
        StudentAttendanceState.OBSERVED: (180, 180, 180),               # Light Gray
        StudentAttendanceState.SPOOF_BLOCKED: (0, 0, 230),              # Bright Red
        StudentAttendanceState.AMBIGUOUS: (0, 215, 255),                # Amber Gold
        StudentAttendanceState.UNKNOWN: (0, 140, 255),                  # Deep Orange
        StudentAttendanceState.INSUFFICIENT_EVIDENCE: (140, 140, 140),   # Gray
        StudentAttendanceState.LEFT: (100, 100, 100),                   # Dark Gray
        StudentAttendanceState.FINALIZED: (0, 180, 0),                  # Green
        StudentAttendanceState.SESSION_NOT_STARTED: (120, 120, 120),    # Dim Gray
    }

    def __init__(
        self,
        font_scale: float = 0.45,
        line_thickness: int = 1,
    ) -> None:
        self.font_scale = font_scale
        self.line_thickness = line_thickness

    def render(
        self,
        image: np.ndarray,
        tracks: Sequence[Track | PersonTrack],
        records: Sequence[StudentSessionRecord],
    ) -> np.ndarray:
        """Render attendance status cards on top of tracked faces.

        Args:
            image: Input BGR frame.
            tracks: Active vision tracks.
            records: Active student attendance records.

        Returns:
            Annotated BGR frame copy.
        """
        if image is None or image.size == 0 or not records or not tracks:
            return image

        canvas = image.copy()

        # Build lookup from track_id to record
        track_to_record: dict[int, StudentSessionRecord] = {}
        for rec in records:
            for tid in rec.associated_track_ids:
                track_to_record[int(tid)] = rec

        for t in tracks:
            tid = getattr(t, "track_id", None)
            bbox = getattr(t, "bbox", None)
            if tid is None or bbox is None:
                continue

            rec = track_to_record.get(int(tid))
            if rec is not None:
                self._draw_attendance_pill(canvas, rec, bbox)

        return canvas

    def _draw_attendance_pill(
        self,
        canvas: np.ndarray,
        record: StudentSessionRecord,
        bbox: BoundingBox,
    ) -> None:
        """Render attendance pill tag."""
        color = self._STATE_COLORS.get(record.state, (150, 150, 150))
        x1, y1 = int(bbox.x1), int(bbox.y1)
        x2, y2 = int(bbox.x2), int(bbox.y2)

        # Label formatting
        label = self._format_label(record)
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), baseline = cv2.getTextSize(label, font, self.font_scale, self.line_thickness)
        pad = 4

        tag_y2 = max(y1 - 2, th + pad * 2)
        tag_y1 = tag_y2 - (th + pad * 2)
        tag_x1 = max(x1, 0)
        tag_x2 = min(tag_x1 + tw + pad * 2 + 4, canvas.shape[1] - 1)

        # Draw semi-transparent background
        sub_img = canvas[tag_y1:tag_y2, tag_x1:tag_x2]
        if sub_img.size > 0:
            rect = np.full(sub_img.shape, 20, dtype=np.uint8)
            cv2.addWeighted(rect, 0.75, sub_img, 0.25, 0, sub_img)

        # Indicator line
        cv2.rectangle(canvas, (tag_x1, tag_y1), (tag_x1 + 3, tag_y2), color, -1)

        # Put text
        cv2.putText(
            canvas,
            label,
            (tag_x1 + pad + 3, tag_y1 + th + pad - 1),
            font,
            self.font_scale,
            color,
            self.line_thickness,
            cv2.LINE_AA,
        )

    def _format_label(self, record: StudentSessionRecord) -> str:
        """Format badge text."""
        id_str = f"[{record.student_id}]"
        name_str = f" {record.student_name}" if record.student_name else ""

        if record.state == StudentAttendanceState.PRESENT:
            return f"PRESENT: {id_str}{name_str}"
        if record.state == StudentAttendanceState.VERIFYING:
            return f"VERIFYING: {id_str} ({record.valid_observation_count} obs)"
        if record.state == StudentAttendanceState.TEMPORARILY_UNOBSERVED:
            return f"UNOBSERVED: {id_str}"
        if record.state == StudentAttendanceState.LEFT:
            return f"LEFT: {id_str}"
        if record.state == StudentAttendanceState.SPOOF_BLOCKED:
            return f"SPOOF BLOCKED: {id_str}"
        if record.state == StudentAttendanceState.AMBIGUOUS:
            return f"AMBIGUOUS: {id_str}"
        return f"{record.state.value.upper()}: {id_str}"
