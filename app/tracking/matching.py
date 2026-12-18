"""Bipartite matching and IoU calculation utilities for multi-object tracking.

Provides vectorized IoU computation and Hungarian algorithm linear assignment
via scipy.optimize.linear_sum_assignment.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.core.contracts import BoundingBox, PersonDetection


def iou_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise Intersection-over-Union (IoU) between two sets of boxes.

    Args:
        boxes_a: Array of shape (N, 4) with rows [x1, y1, x2, y2].
        boxes_b: Array of shape (M, 4) with rows [x1, y1, x2, y2].

    Returns:
        IoU matrix of shape (N, M) with values in [0.0, 1.0].
    """
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)

    boxes_a = boxes_a.astype(np.float32)
    boxes_b = boxes_b.astype(np.float32)

    # Intersection coordinates
    inter_x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    inter_y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    inter_x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    inter_y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    # Areas
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    area_a = np.maximum(0.0, area_a)
    area_b = np.maximum(0.0, area_b)

    union_area = area_a[:, None] + area_b[None, :] - inter_area
    union_area = np.maximum(union_area, 1e-6)

    return inter_area / union_area


def bbox_to_xyxy(bbox: BoundingBox) -> list[float]:
    """Convert BoundingBox to [x1, y1, x2, y2] list."""
    return [bbox.x1, bbox.y1, bbox.x2, bbox.y2]


def linear_assignment(
    cost_matrix: np.ndarray,
    cost_limit: float,
) -> tuple[np.ndarray, list[int], list[int]]:
    """Solve the linear sum assignment problem with a maximum cost threshold.

    Args:
        cost_matrix: 2D cost matrix of shape (N, M).
        cost_limit: Maximum allowed cost for an assignment to be accepted.

    Returns:
        Tuple of:
            - matches: array of shape (K, 2) where each row is [row_idx, col_idx]
            - unmatched_rows: indices of rows with no accepted assignment
            - unmatched_cols: indices of columns with no accepted assignment
    """
    if cost_matrix.size == 0:
        return (
            np.empty((0, 2), dtype=int),
            list(range(cost_matrix.shape[0])),
            list(range(cost_matrix.shape[1])),
        )

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matched_rows = []
    matched_cols = []
    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] <= cost_limit:
            matched_rows.append(r)
            matched_cols.append(c)

    matches = (
        np.column_stack([matched_rows, matched_cols])
        if matched_rows
        else np.empty((0, 2), dtype=int)
    )

    unmatched_rows = [r for r in range(cost_matrix.shape[0]) if r not in matched_rows]
    unmatched_cols = [c for c in range(cost_matrix.shape[1]) if c not in matched_cols]

    return matches, unmatched_rows, unmatched_cols


def match_detections_to_tracks(
    detections: list[PersonDetection],
    track_boxes: list[BoundingBox],
    iou_threshold: float,
) -> tuple[np.ndarray, list[int], list[int]]:
    """Match detections to track bounding boxes based on IoU distance (1 - IoU).

    Args:
        detections: List of person detections.
        track_boxes: List of predicted track bounding boxes.
        iou_threshold: Minimum IoU required for a valid match.

    Returns:
        Tuple of:
            - matches: array of [det_idx, track_idx] pairs
            - unmatched_detections: indices of detections not matched to any track
            - unmatched_tracks: indices of tracks not matched to any detection
    """
    if not detections or not track_boxes:
        return (
            np.empty((0, 2), dtype=int),
            list(range(len(detections))),
            list(range(len(track_boxes))),
        )

    det_array = np.array([bbox_to_xyxy(d.bbox) for d in detections], dtype=np.float32)
    trk_array = np.array([bbox_to_xyxy(b) for b in track_boxes], dtype=np.float32)

    iou_matrix = iou_batch(det_array, trk_array)
    cost_matrix = 1.0 - iou_matrix
    cost_limit = 1.0 - iou_threshold

    return linear_assignment(cost_matrix, cost_limit)
