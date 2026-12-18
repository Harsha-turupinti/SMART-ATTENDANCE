"""Face processing scheduler and bounded track-face observation cache.

In high-density classroom environments (30-60 students), processing every person
on every single frame causes unnecessary computational bottlenecks.
FaceProcessingScheduler throttles processing frequency adaptively:
- Newly confirmed tracks are processed frequently until sufficient high-quality
  observations are accumulated.
- Established tracks with good facial evidence are throttled to a periodic maintenance rate.
- Tracks with poor quality or extreme poses are prioritized for re-evaluation.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from app.core.contracts import FaceObservation, FaceQualityResult, PersonTrack

logger = logging.getLogger("smart_attendance.face.scheduler")


class TrackFaceCache:
    """Bounded cache storing the highest quality face observations per track ID."""

    def __init__(
        self,
        max_observations_per_track: int = 15,
        max_cached_tracks: int = 200,
    ) -> None:
        self._max_obs = max_observations_per_track
        self._max_tracks = max_cached_tracks
        # Mapping: track_id -> list of (FaceObservation, FaceQualityResult)
        self._cache: dict[int, list[tuple[FaceObservation, FaceQualityResult]]] = {}
        self._last_seen: dict[int, float] = {}

    def add(
        self,
        track_id: int,
        observation: FaceObservation,
        quality: FaceQualityResult,
    ) -> None:
        """Add an observation and quality assessment to the track cache."""
        self._last_seen[track_id] = time.time()

        if track_id not in self._cache:
            if len(self._cache) >= self._max_tracks:
                self._evict_oldest_track()
            self._cache[track_id] = []

        obs_list = self._cache[track_id]
        obs_list.append((observation, quality))

        # Sort descending by overall quality score, keeping top N
        obs_list.sort(key=lambda item: item[1].overall_score, reverse=True)
        if len(obs_list) > self._max_obs:
            self._cache[track_id] = obs_list[: self._max_obs]

    def get_best(
        self,
        track_id: int,
        top_k: int = 5,
        usable_only: bool = True,
    ) -> list[tuple[FaceObservation, FaceQualityResult]]:
        """Retrieve top-K highest quality face observations for a track."""
        obs_list = self._cache.get(track_id, [])
        if usable_only:
            filtered = [item for item in obs_list if item[1].is_usable]
            return filtered[:top_k]
        return obs_list[:top_k]

    def count_usable(self, track_id: int) -> int:
        """Count how many usable observations have been captured for this track."""
        return sum(1 for _, q in self._cache.get(track_id, []) if q.is_usable)

    def prune_stale(self, active_track_ids: set[int], ttl_seconds: float = 60.0) -> None:
        """Evict tracks that are no longer active and have exceeded TTL."""
        now = time.time()
        stale_ids = [
            tid
            for tid, t_seen in self._last_seen.items()
            if tid not in active_track_ids and (now - t_seen) > ttl_seconds
        ]
        for tid in stale_ids:
            self._cache.pop(tid, None)
            self._last_seen.pop(tid, None)

    def _evict_oldest_track(self) -> None:
        if not self._last_seen:
            return
        oldest_tid = min(self._last_seen.items(), key=lambda x: x[1])[0]
        self._cache.pop(oldest_tid, None)
        self._last_seen.pop(oldest_tid, None)

    def clear(self) -> None:
        self._cache.clear()
        self._last_seen.clear()


class FaceProcessingScheduler:
    """Adaptive scheduler for track-level face detection and quality assessment."""

    def __init__(
        self,
        base_interval_frames: int = 2,
        throttled_interval_frames: int = 15,
        target_usable_count: int = 5,
        cache: Optional[TrackFaceCache] = None,
    ) -> None:
        self._base_interval = base_interval_frames
        self._throttled_interval = throttled_interval_frames
        self._target_usable = target_usable_count
        self.cache = cache or TrackFaceCache()
        # track_id -> last_processed_frame_id
        self._last_processed_frame: dict[int, int] = {}

    def filter_tracks_to_process(
        self,
        tracks: list[PersonTrack],
        current_frame_id: int,
    ) -> list[PersonTrack]:
        """Filter tracks that should be processed on this frame based on adaptive cadence."""
        active_ids = {t.track_id for t in tracks}
        self.cache.prune_stale(active_ids)

        selected: list[PersonTrack] = []
        for trk in tracks:
            if self.should_process(trk, current_frame_id):
                selected.append(trk)

        return selected

    def should_process(
        self,
        track: PersonTrack,
        current_frame_id: int,
    ) -> bool:
        """Determine if a person track is due for face detection and quality analysis."""
        tid = track.track_id
        last_frame = self._last_processed_frame.get(tid, -1)
        frames_elapsed = current_frame_id - last_frame

        # Always process on first encounter
        if last_frame < 0:
            return True

        usable_count = self.cache.count_usable(tid)

        # If we have gathered enough high-quality evidence, throttle down
        if usable_count >= self._target_usable:
            interval = self._throttled_interval
        else:
            interval = self._base_interval

        return frames_elapsed >= interval

    def record_processed(self, track_id: int, frame_id: int) -> None:
        """Record that a track was processed at the given frame ID."""
        self._last_processed_frame[track_id] = frame_id

    def reset(self) -> None:
        """Reset scheduler and cache state."""
        self._last_processed_frame.clear()
        self.cache.clear()
