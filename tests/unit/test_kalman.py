"""Unit tests for KalmanBoxTracker."""

from __future__ import annotations

import numpy as np
import pytest

from app.core.contracts import BoundingBox
from app.tracking.kalman import KalmanBoxTracker


class TestKalmanBoxTracker:
    @pytest.fixture
    def initial_bbox(self) -> BoundingBox:
        return BoundingBox(x1=100.0, y1=100.0, x2=200.0, y2=300.0)

    def test_initialization(self, initial_bbox: BoundingBox) -> None:
        tracker = KalmanBoxTracker(initial_bbox)
        curr = tracker.get_current_bbox()
        assert abs(curr.x1 - initial_bbox.x1) < 1e-3
        assert abs(curr.y1 - initial_bbox.y1) < 1e-3
        assert abs(curr.x2 - initial_bbox.x2) < 1e-3
        assert abs(curr.y2 - initial_bbox.y2) < 1e-3
        vx, vy = tracker.velocity
        assert abs(vx) < 1e-5
        assert abs(vy) < 1e-5

    def test_predict_stationary(self, initial_bbox: BoundingBox) -> None:
        tracker = KalmanBoxTracker(initial_bbox)
        pred = tracker.predict()
        # Without velocity, position should remain nearly identical
        assert abs(pred.x1 - initial_bbox.x1) < 1.0
        assert abs(pred.y1 - initial_bbox.y1) < 1.0
        assert abs(pred.x2 - initial_bbox.x2) < 1.0
        assert abs(pred.y2 - initial_bbox.y2) < 1.0

    def test_predict_and_update_motion(self, initial_bbox: BoundingBox) -> None:
        tracker = KalmanBoxTracker(initial_bbox)

        # Move box steadily rightwards (+10 pixels per frame)
        for i in range(1, 6):
            pred = tracker.predict()
            new_box = BoundingBox(
                x1=initial_bbox.x1 + i * 10.0,
                y1=initial_bbox.y1,
                x2=initial_bbox.x2 + i * 10.0,
                y2=initial_bbox.y2,
            )
            tracker.update(new_box)

        vx, vy = tracker.velocity
        # Velocity in x should be positive (around 5-10 px/frame)
        assert vx > 1.0
        assert abs(vy) < 2.0

        # Next prediction should project forward in the direction of motion
        next_pred = tracker.predict()
        assert next_pred.x1 > (initial_bbox.x1 + 50.0)

    def test_numerical_stability(self) -> None:
        # Extreme aspect ratio and very small/large boxes
        tiny_box = BoundingBox(x1=0.1, y1=0.1, x2=1.1, y2=2.1)
        tracker = KalmanBoxTracker(tiny_box)
        for _ in range(20):
            pred = tracker.predict()
            assert not np.isnan(pred.x1)
            assert not np.isnan(pred.y1)
            assert not np.isinf(pred.x2)
            tracker.update(pred)
