"""Internal mutable track representation for tracking engines.

Maintains Kalman filter state, lifecycle state machine (TENTATIVE -> CONFIRMED -> LOST -> REMOVED),
bounded observation history, and converts to the public immutable ``PersonTrack`` contract.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime
from typing import Optional

from app.core.contracts import BoundingBox, PersonDetection, PersonTrack, TrackObservation
from app.core.types import ObservationType, PersonState, TrackId, TrackState
from app.tracking.kalman import KalmanBoxTracker


class TrackInternal:
    """Internal mutable tracking object.

    Updated each frame by the tracker algorithm. Emits immutable ``PersonTrack``
    objects for downstream pipeline consumption.
    """

    def __init__(
        self,
        track_id: TrackId,
        source_id: str,
        detection: PersonDetection,
        frame_id: int,
        timestamp: datetime,
        min_hits: int = 3,
        max_lost_frames: int = 30,
        history_size: int = 30,
    ) -> None:
        self.track_id = track_id
        self.source_id = source_id
        self.min_hits = min_hits
        self.max_lost_frames = max_lost_frames
        self.history_size = history_size

        # Kalman Filter state estimator
        self.kalman = KalmanBoxTracker(detection.bbox)

        # Lifecycle state
        self.track_state = (
            TrackState.CONFIRMED if min_hits <= 1 else TrackState.TENTATIVE
        )
        self.observation_type = ObservationType.DETECTED
        self.confidence = float(detection.confidence)

        # Counters
        self.age = 1
        self.hits = 1
        self.consecutive_hits = 1
        self.consecutive_misses = 0

        # Timestamps
        self.first_seen_timestamp = timestamp
        self.last_seen_timestamp = timestamp

        # High-level state machine placeholder
        self.person_state = PersonState.NEW

        # Bounded observation history
        self.history: deque[TrackObservation] = deque(maxlen=history_size)
        self.history.append(
            TrackObservation(
                frame_id=frame_id,
                timestamp=timestamp,
                bbox=detection.bbox,
                confidence=detection.confidence,
                observation_type=ObservationType.DETECTED,
            )
        )

    def predict(self) -> BoundingBox:
        """Advance Kalman filter by one frame and increment age."""
        predicted_box = self.kalman.predict()
        self.age += 1
        self.observation_type = ObservationType.PREDICTED
        return predicted_box

    def update(
        self,
        detection: PersonDetection,
        frame_id: int,
        timestamp: datetime,
    ) -> None:
        """Update track with a newly associated detection measurement.

        Args:
            detection: The matched person detection.
            frame_id: Current frame sequence number.
            timestamp: Current frame timestamp.
        """
        self.kalman.update(detection.bbox)
        self.confidence = float(detection.confidence)
        self.hits += 1
        self.consecutive_hits += 1
        self.consecutive_misses = 0
        self.observation_type = ObservationType.DETECTED
        self.last_seen_timestamp = timestamp

        # Lifecycle transition
        if self.track_state == TrackState.TENTATIVE:
            if self.consecutive_hits >= self.min_hits:
                self.track_state = TrackState.CONFIRMED
        elif self.track_state == TrackState.LOST:
            # Recovered from occlusion / coasting!
            self.track_state = TrackState.CONFIRMED

        self.history.append(
            TrackObservation(
                frame_id=frame_id,
                timestamp=timestamp,
                bbox=detection.bbox,
                confidence=detection.confidence,
                observation_type=ObservationType.DETECTED,
            )
        )

    def mark_missed(self, frame_id: int, timestamp: datetime) -> None:
        """Mark track as having missed detection association in the current frame."""
        self.consecutive_hits = 0
        self.consecutive_misses += 1
        self.observation_type = ObservationType.PREDICTED

        if self.track_state == TrackState.TENTATIVE:
            # Tentative track that missed before confirmation is immediately removed
            self.track_state = TrackState.REMOVED
        elif self.track_state == TrackState.CONFIRMED:
            self.track_state = TrackState.LOST
        elif self.track_state == TrackState.LOST:
            if self.consecutive_misses > self.max_lost_frames:
                self.track_state = TrackState.REMOVED

        predicted_bbox = self.kalman.get_current_bbox()
        self.history.append(
            TrackObservation(
                frame_id=frame_id,
                timestamp=timestamp,
                bbox=predicted_bbox,
                confidence=self.confidence,
                observation_type=ObservationType.PREDICTED,
            )
        )

    def get_current_bbox(self) -> BoundingBox:
        """Return the current estimated bounding box."""
        return self.kalman.get_current_bbox()

    @property
    def is_active(self) -> bool:
        """Whether this track should still be maintained in tracker active set."""
        return self.track_state != TrackState.REMOVED

    def to_person_track(self) -> PersonTrack:
        """Convert internal mutable state to immutable public PersonTrack contract."""
        return PersonTrack(
            track_id=self.track_id,
            source_id=self.source_id,
            bbox=self.get_current_bbox(),
            confidence=self.confidence,
            track_state=self.track_state,
            observation_type=self.observation_type,
            age=self.age,
            hits=self.hits,
            consecutive_hits=self.consecutive_hits,
            consecutive_misses=self.consecutive_misses,
            time_since_update=self.consecutive_misses,
            state=self.person_state,
            first_seen_timestamp=self.first_seen_timestamp,
            last_seen_timestamp=self.last_seen_timestamp,
            velocity=self.kalman.velocity,
            history=list(self.history),
        )
