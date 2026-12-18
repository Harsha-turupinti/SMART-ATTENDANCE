"""Per-track observation buffer for Phase 6 temporal liveness evidence accumulation.

Thread-safe, bounded, timestamp-aware deque buffer maintaining recent
observations per track within a configured temporal rolling window.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import threading
from typing import Optional

from app.core.contracts import TemporalObservationEntry
from app.core.types import TrackId


class TemporalBuffer:
    """Thread-safe multi-track rolling window buffer.

    Maintains a bounded deque of TemporalObservationEntry for each active track.
    Automatically prunes entries that fall outside the temporal window
    (based on observation timestamps, not frame count) and enforces a maximum
    buffer length.
    """

    def __init__(
        self,
        window_duration_seconds: float = 3.0,
        max_observations: int = 90,
    ) -> None:
        """Initialize the temporal buffer.

        Args:
            window_duration_seconds: Rolling window lifespan in seconds.
            max_observations: Hard upper limit on entries per track deque.
        """
        self._window_duration_seconds = max(0.1, float(window_duration_seconds))
        self._max_observations = max(2, int(max_observations))
        self._lock = threading.RLock()
        self._tracks: dict[TrackId, deque[TemporalObservationEntry]] = {}

    @property
    def window_duration_seconds(self) -> float:
        return self._window_duration_seconds

    @property
    def max_observations(self) -> int:
        return self._max_observations

    def add_observation(self, entry: TemporalObservationEntry) -> TemporalObservationEntry:
        """Add an observation entry to the track's buffer and prune old entries.

        If a previous entry exists for this track, deltas (displacement, pose change,
        and frame interval) are automatically calculated and returned in an updated entry.

        Args:
            entry: The new observation entry to add.

        Returns:
            The entry as added (with deltas populated if needed).
        """
        with self._lock:
            track_id = entry.track_id
            if track_id not in self._tracks:
                self._tracks[track_id] = deque(maxlen=self._max_observations)

            track_deque = self._tracks[track_id]

            # If there's a previous entry, compute deltas if not already set
            enriched_entry = entry
            if len(track_deque) > 0:
                prev = track_deque[-1]
                # Check if deltas need populating
                disp = entry.bbox_displacement_px
                dyaw = entry.pose_delta_yaw
                dpitch = entry.pose_delta_pitch
                interval = entry.frame_interval_ms

                if disp == 0.0:
                    c1_x = (entry.face_bbox.x1 + entry.face_bbox.x2) / 2.0
                    c1_y = (entry.face_bbox.y1 + entry.face_bbox.y2) / 2.0
                    c0_x = (prev.face_bbox.x1 + prev.face_bbox.x2) / 2.0
                    c0_y = (prev.face_bbox.y1 + prev.face_bbox.y2) / 2.0
                    disp = float(((c1_x - c0_x) ** 2 + (c1_y - c0_y) ** 2) ** 0.5)

                if dyaw == 0.0:
                    dyaw = abs(entry.yaw - prev.yaw)
                if dpitch == 0.0:
                    dpitch = abs(entry.pitch - prev.pitch)
                if interval == 0.0:
                    t1 = entry.timestamp if entry.timestamp.tzinfo else entry.timestamp.replace(tzinfo=timezone.utc)
                    t0 = prev.timestamp if prev.timestamp.tzinfo else prev.timestamp.replace(tzinfo=timezone.utc)
                    interval = max(0.0, (t1 - t0).total_seconds() * 1000.0)

                enriched_entry = entry.model_copy(
                    update={
                        "bbox_displacement_px": disp,
                        "pose_delta_yaw": dyaw,
                        "pose_delta_pitch": dpitch,
                        "frame_interval_ms": interval,
                    }
                )

            track_deque.append(enriched_entry)
            self._prune_track_window(track_id)
            return enriched_entry

    def get_window(self, track_id: TrackId) -> list[TemporalObservationEntry]:
        """Retrieve a snapshot list of valid window observations for a track.

        Returns an empty list if track is unknown or buffer is empty.
        """
        with self._lock:
            if track_id not in self._tracks:
                return []
            self._prune_track_window(track_id)
            return list(self._tracks[track_id])

    def get_observation_count(self, track_id: TrackId) -> int:
        """Return the number of active observations in window for track."""
        with self._lock:
            if track_id not in self._tracks:
                return 0
            self._prune_track_window(track_id)
            return len(self._tracks[track_id])

    def get_track_duration(self, track_id: TrackId) -> float:
        """Return the duration spanned by the track's buffer in seconds."""
        with self._lock:
            if track_id not in self._tracks or len(self._tracks[track_id]) < 2:
                return 0.0
            self._prune_track_window(track_id)
            deque_ref = self._tracks[track_id]
            if len(deque_ref) < 2:
                return 0.0
            t_first = deque_ref[0].timestamp
            t_last = deque_ref[-1].timestamp
            t1 = t_last if t_last.tzinfo else t_last.replace(tzinfo=timezone.utc)
            t0 = t_first if t_first.tzinfo else t_first.replace(tzinfo=timezone.utc)
            return max(0.0, (t1 - t0).total_seconds())

    def expire_track(self, track_id: TrackId) -> None:
        """Remove and clear all history for a track when lost or terminated."""
        with self._lock:
            self._tracks.pop(track_id, None)

    def active_track_ids(self) -> set[TrackId]:
        """Return the set of all track IDs currently buffered."""
        with self._lock:
            return set(self._tracks.keys())

    def clear(self) -> None:
        """Clear all buffered data for all tracks."""
        with self._lock:
            self._tracks.clear()

    def _prune_track_window(self, track_id: TrackId) -> None:
        """Prune entries from track deque that exceed window_duration_seconds."""
        track_deque = self._tracks.get(track_id)
        if not track_deque or len(track_deque) == 0:
            return

        latest_time = track_deque[-1].timestamp
        latest_utc = latest_time if latest_time.tzinfo else latest_time.replace(tzinfo=timezone.utc)

        while len(track_deque) > 1:
            oldest_time = track_deque[0].timestamp
            oldest_utc = oldest_time if oldest_time.tzinfo else oldest_time.replace(tzinfo=timezone.utc)
            age_seconds = (latest_utc - oldest_utc).total_seconds()
            if age_seconds > self._window_duration_seconds:
                track_deque.popleft()
            else:
                break
