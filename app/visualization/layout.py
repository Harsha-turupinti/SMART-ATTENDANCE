"""Collision-aware label placement engine.

Computes non-overlapping anchor positions for per-student overlay labels.
Prefers placing labels above the person bounding box; falls back to
below → left → right, then clamps to frame bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from app.visualization.types import StudentOverlay


@dataclass
class _Rect:
    x1: int
    y1: int
    x2: int
    y2: int

    def intersects(self, other: "_Rect") -> bool:
        return not (
            self.x2 <= other.x1
            or self.x1 >= other.x2
            or self.y2 <= other.y1
            or self.y1 >= other.y2
        )

    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)


class LabelPlacementEngine:
    """Assigns non-overlapping label anchor positions to StudentOverlay objects.

    Usage::

        engine = LabelPlacementEngine()
        engine.assign(overlays, frame_width=1280, frame_height=720,
                      label_width=180, label_height=56)
    """

    # How much padding to leave between a label and person/face boxes
    _PADDING = 6

    def assign(
        self,
        overlays: list[StudentOverlay],
        frame_width: int,
        frame_height: int,
        label_width: int = 180,
        label_height: int = 56,
    ) -> None:
        """Compute and assign ``label_anchor`` for each overlay in-place.

        Args:
            overlays:     Mutable list of StudentOverlay objects.
            frame_width:  Frame width in pixels.
            frame_height: Frame height in pixels.
            label_width:  Expected label block width in pixels.
            label_height: Expected label block height in pixels.
        """
        placed: list[_Rect] = []

        # Collect all face bounding rects to avoid placing labels over them
        face_rects: list[_Rect] = []
        for ov in overlays:
            if ov.face_bbox:
                fx1, fy1, fx2, fy2 = ov.face_bbox
                face_rects.append(_Rect(fx1, fy1, fx2, fy2))

        for ov in overlays:
            anchor = self._best_anchor(
                ov=ov,
                frame_width=frame_width,
                frame_height=frame_height,
                label_width=label_width,
                label_height=label_height,
                placed=placed,
                face_rects=face_rects,
            )
            # Assign anchor (mutate the dataclass in-place)
            object.__setattr__(ov, "label_anchor", anchor) if hasattr(ov, "__dataclass_fields__") else setattr(ov, "label_anchor", anchor)
            if anchor:
                lx1, ly1 = anchor
                placed.append(_Rect(lx1, ly1, lx1 + label_width, ly1 + label_height))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _best_anchor(
        self,
        ov: StudentOverlay,
        frame_width: int,
        frame_height: int,
        label_width: int,
        label_height: int,
        placed: list[_Rect],
        face_rects: list[_Rect],
    ) -> Optional[tuple[int, int]]:
        """Return the best (x, y) top-left anchor for the label block."""
        ref_box = ov.person_bbox or ov.face_bbox
        if ref_box is None:
            return None

        bx1, by1, bx2, by2 = ref_box
        pad = self._PADDING

        # Candidate placements: above, below, left, right
        candidates = [
            (bx1, by1 - label_height - pad),            # above
            (bx1, by2 + pad),                            # below
            (bx1 - label_width - pad, by1),              # left
            (bx2 + pad, by1),                            # right
        ]

        for cx, cy in candidates:
            # Clamp to frame
            cx = max(0, min(cx, frame_width - label_width))
            cy = max(0, min(cy, frame_height - label_height))

            candidate_rect = _Rect(cx, cy, cx + label_width, cy + label_height)

            # Check collision with already-placed labels
            collides_label = any(candidate_rect.intersects(p) for p in placed)
            if collides_label:
                continue

            # Check collision with face boxes (avoid obscuring faces)
            collides_face = any(
                candidate_rect.intersects(fr)
                for fr in face_rects
                # Skip the face that belongs to this overlay
                if not (ov.face_bbox and fr.x1 == ov.face_bbox[0] and fr.y1 == ov.face_bbox[1])
            )
            if collides_face:
                continue

            return (cx, cy)

        # Fallback: force above, clamped — accept overlap rather than hide label
        cx = max(0, min(bx1, frame_width - label_width))
        cy = max(0, by1 - label_height - pad)
        cy = max(0, cy)
        return (cx, cy)
