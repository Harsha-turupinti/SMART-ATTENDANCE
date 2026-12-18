"""Kalman filter for bounding box tracking.

Implements the standard 8-dimensional state vector formulation used in
ByteTrack and BoT-SORT:
    x = [cx, cy, a, h, vx, vy, va, vh]^T
where (cx, cy) is the box center, a = w/h is the aspect ratio,
h is the height, and (vx, vy, va, vh) are their respective velocities.
"""

from __future__ import annotations

import numpy as np

from app.core.contracts import BoundingBox


class KalmanBoxTracker:
    """Kalman filter for single bounding box state estimation and prediction.

    8-state Kalman Filter:
      - State: [cx, cy, a, h, vx, vy, va, vh]^T
      - Measurement: [cx, cy, a, h]^T
    """

    _STD_WEIGHT_POSITION = 1.0 / 20.0
    _STD_WEIGHT_VELOCITY = 1.0 / 160.0

    def __init__(self, bbox: BoundingBox) -> None:
        """Initialize Kalman filter from initial bounding box measurement."""
        # 8x8 State transition matrix
        self._motion_mat = np.eye(8, 8, dtype=np.float32)
        for i in range(4):
            self._motion_mat[i, i + 4] = 1.0

        # 4x8 Measurement projection matrix
        self._update_mat = np.eye(4, 8, dtype=np.float32)

        # Convert initial bbox to measurement z
        z = self._bbox_to_z(bbox)

        # Initial state mean
        self._mean = np.zeros(8, dtype=np.float32)
        self._mean[:4] = z

        # Initial state covariance
        h = max(1.0, float(z[3]))
        std = [
            2.0 * self._STD_WEIGHT_POSITION * h,
            2.0 * self._STD_WEIGHT_POSITION * h,
            1e-2,
            2.0 * self._STD_WEIGHT_POSITION * h,
            10.0 * self._STD_WEIGHT_VELOCITY * h,
            10.0 * self._STD_WEIGHT_VELOCITY * h,
            1e-5,
            10.0 * self._STD_WEIGHT_VELOCITY * h,
        ]
        self._covariance = np.diag(np.square(std)).astype(np.float32)

    @staticmethod
    def _bbox_to_z(bbox: BoundingBox) -> np.ndarray:
        """Convert BoundingBox to [cx, cy, a, h] measurement vector."""
        w = max(1.0, bbox.width)
        h = max(1.0, bbox.height)
        cx = bbox.x1 + w / 2.0
        cy = bbox.y1 + h / 2.0
        a = w / h
        return np.array([cx, cy, a, h], dtype=np.float32)

    @staticmethod
    def _z_to_bbox(z: np.ndarray) -> BoundingBox:
        """Convert [cx, cy, a, h] to BoundingBox."""
        cx, cy, a, h = float(z[0]), float(z[1]), float(z[2]), float(z[3])
        h = max(1.0, h)
        a = max(1e-4, a)
        w = a * h
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0
        return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)

    def predict(self) -> BoundingBox:
        """Advance state by one time step without measurement.

        Returns:
            Predicted bounding box.
        """
        h = max(1.0, float(self._mean[3]))
        std_pos = [
            2.0 * self._STD_WEIGHT_POSITION * h,
            2.0 * self._STD_WEIGHT_POSITION * h,
            1e-2,
            2.0 * self._STD_WEIGHT_POSITION * h,
        ]
        std_vel = [
            10.0 * self._STD_WEIGHT_VELOCITY * h,
            10.0 * self._STD_WEIGHT_VELOCITY * h,
            1e-5,
            10.0 * self._STD_WEIGHT_VELOCITY * h,
        ]
        motion_cov = np.diag(np.square(std_pos + std_vel)).astype(np.float32)

        self._mean = np.dot(self._motion_mat, self._mean)
        self._covariance = (
            np.linalg.multi_dot([self._motion_mat, self._covariance, self._motion_mat.T])
            + motion_cov
        )
        return self._z_to_bbox(self._mean[:4])

    def update(self, bbox: BoundingBox) -> None:
        """Update state with new observed bounding box measurement.

        Args:
            bbox: The measured bounding box from detector.
        """
        z = self._bbox_to_z(bbox)
        h = max(1.0, float(z[3]))
        std = [
            self._STD_WEIGHT_POSITION * h,
            self._STD_WEIGHT_POSITION * h,
            1e-1,
            self._STD_WEIGHT_POSITION * h,
        ]
        meas_cov = np.diag(np.square(std)).astype(np.float32)

        # Innovation: y = z - H * x
        projected_mean = np.dot(self._update_mat, self._mean)
        projected_cov = (
            np.linalg.multi_dot([self._update_mat, self._covariance, self._update_mat.T])
            + meas_cov
        )

        # Kalman gain: K = P * H^T * inv(S)
        kalman_gain = np.linalg.solve(
            projected_cov.T,
            np.dot(self._covariance, self._update_mat.T).T,
        ).T

        innovation = z - projected_mean
        self._mean = self._mean + np.dot(kalman_gain, innovation)
        # Joseph form / stabilized update: P = (I - K*H) * P
        i_kh = np.eye(8, dtype=np.float32) - np.dot(kalman_gain, self._update_mat)
        self._covariance = np.dot(i_kh, self._covariance)

    def get_current_bbox(self) -> BoundingBox:
        """Return the current estimated bounding box."""
        return self._z_to_bbox(self._mean[:4])

    @property
    def velocity(self) -> tuple[float, float]:
        """Estimated velocity (vx, vy) in pixels/frame."""
        return float(self._mean[4]), float(self._mean[5])
