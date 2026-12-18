"""Unit tests for matching utilities (IoU, Hungarian algorithm)."""

from __future__ import annotations

import numpy as np
import pytest

from app.core.contracts import BoundingBox, PersonDetection
from app.tracking.matching import (
    iou_batch,
    linear_assignment,
    match_detections_to_tracks,
)


class TestMatching:
    def test_iou_identical_boxes(self) -> None:
        boxes_a = np.array([[10, 10, 50, 50]], dtype=np.float32)
        boxes_b = np.array([[10, 10, 50, 50]], dtype=np.float32)
        iou = iou_batch(boxes_a, boxes_b)
        assert abs(iou[0, 0] - 1.0) < 1e-4

    def test_iou_disjoint_boxes(self) -> None:
        boxes_a = np.array([[0, 0, 10, 10]], dtype=np.float32)
        boxes_b = np.array([[20, 20, 30, 30]], dtype=np.float32)
        iou = iou_batch(boxes_a, boxes_b)
        assert iou[0, 0] == 0.0

    def test_iou_half_overlap(self) -> None:
        # Box A: [0, 0, 20, 10], area = 200
        # Box B: [10, 0, 30, 10], area = 200
        # Intersection: [10, 0, 20, 10], area = 100
        # Union: 200 + 200 - 100 = 300
        # IoU = 100 / 300 = 1/3
        boxes_a = np.array([[0, 0, 20, 10]], dtype=np.float32)
        boxes_b = np.array([[10, 0, 30, 10]], dtype=np.float32)
        iou = iou_batch(boxes_a, boxes_b)
        assert abs(iou[0, 0] - (1.0 / 3.0)) < 1e-4

    def test_iou_empty_inputs(self) -> None:
        empty = np.empty((0, 4), dtype=np.float32)
        non_empty = np.array([[0, 0, 10, 10]], dtype=np.float32)
        assert iou_batch(empty, non_empty).shape == (0, 1)
        assert iou_batch(non_empty, empty).shape == (1, 0)
        assert iou_batch(empty, empty).shape == (0, 0)

    def test_linear_assignment_optimal(self) -> None:
        # Matrix 2x2:
        # [0.1, 0.9]
        # [0.8, 0.2]
        cost = np.array([[0.1, 0.9], [0.8, 0.2]], dtype=np.float32)
        matches, unmatched_r, unmatched_c = linear_assignment(cost, cost_limit=0.5)
        assert len(matches) == 2
        assert list(matches[0]) == [0, 0]
        assert list(matches[1]) == [1, 1]
        assert len(unmatched_r) == 0
        assert len(unmatched_c) == 0

    def test_linear_assignment_cost_limit_rejection(self) -> None:
        # Costs all above threshold
        cost = np.array([[0.8, 0.9], [0.85, 0.95]], dtype=np.float32)
        matches, unmatched_r, unmatched_c = linear_assignment(cost, cost_limit=0.5)
        assert len(matches) == 0
        assert unmatched_r == [0, 1]
        assert unmatched_c == [0, 1]

    def test_match_detections_to_tracks(self) -> None:
        dets = [
            PersonDetection(bbox=BoundingBox(x1=0, y1=0, x2=10, y2=10), confidence=0.9),
            PersonDetection(bbox=BoundingBox(x1=100, y1=100, x2=110, y2=110), confidence=0.8),
        ]
        trk_boxes = [
            BoundingBox(x1=1, y1=1, x2=11, y2=11),   # close to det 0
            BoundingBox(x1=500, y1=500, x2=510, y2=510),  # far away
        ]

        matches, unmatched_dets, unmatched_trks = match_detections_to_tracks(
            dets, trk_boxes, iou_threshold=0.3
        )
        assert len(matches) == 1
        assert list(matches[0]) == [0, 0]
        assert unmatched_dets == [1]
        assert unmatched_trks == [1]
