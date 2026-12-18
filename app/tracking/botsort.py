"""BoT-SORT multi-object tracking provider (fixed-camera optimized).

Implements the BoT-SORT tracker architecture:
  "BoT-SORT: Robust Associations Multi-Pedestrian Tracker"
  (Aharon et al., arXiv 2022)

Features:
- Compatible with Tracker ABC and TrackingConfig
- Dual-stage association with IoU cost matrix
- Extensible ReID feature embedding hook (disabled by default for CPU performance)
- Extensible GMC (Global Motion Compensation) hook (disabled by default for fixed classroom camera)
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Optional

from app.config.schema import TrackingConfig
from app.core.contracts import Frame, PersonDetection, PersonTrack, TrackingResult
from app.core.interfaces import Tracker
from app.core.types import TrackId, TrackState
from app.tracking.matching import match_detections_to_tracks
from app.tracking.track import TrackInternal

logger = logging.getLogger(__name__)


class BoTSortTracker(Tracker):
    """BoT-SORT multi-object person tracker."""

    def __init__(self, config: Optional[TrackingConfig] = None) -> None:
        self._config = config or TrackingConfig()
        self._tracks: dict[int, TrackInternal] = {}
        self._next_id: int = 1
        self._session_id: str = ""
        self._initialized: bool = False

    @property
    def tracker_name(self) -> str:
        return "botsort"

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def session_id(self) -> str:
        return self._session_id

    def initialize(self) -> None:
        """Initialize tracker state."""
        self._tracks.clear()
        self._next_id = 1
        self._session_id = str(uuid.uuid4())
        self._initialized = True
        logger.info(
            "BoTSortTracker initialized (session=%s, gmc=%s, reid=%s)",
            self._session_id[:8],
            self._config.gmc_enabled,
            self._config.reid_enabled,
        )

    def reset(self) -> None:
        """Reset all tracks and track ID counter."""
        self._tracks.clear()
        self._next_id = 1
        self._session_id = str(uuid.uuid4())
        logger.info("BoTSortTracker reset (new session=%s)", self._session_id[:8])

    def shutdown(self) -> None:
        """Release tracker resources."""
        self._tracks.clear()
        self._initialized = False
        logger.info("BoTSortTracker shut down")

    def get_active_tracks(self) -> list[PersonTrack]:
        """Return currently active PersonTrack objects."""
        return [
            track.to_person_track()
            for track in self._tracks.values()
            if track.is_active
        ]

    def update(
        self,
        detections: list[PersonDetection],
        frame: Frame,
    ) -> list[PersonTrack]:
        """Update tracker with detections and return active tracks."""
        result = self.update_with_result(detections, frame)
        return result.tracks

    def update_with_result(
        self,
        detections: list[PersonDetection],
        frame: Frame,
    ) -> TrackingResult:
        """Full update pass returning a TrackingResult."""
        t0 = time.perf_counter()

        frame_id = frame.sequence_number
        timestamp = frame.timestamp
        source_id = frame.source_id

        # 1. Predict active tracks
        active_tracks = list(self._tracks.values())
        predicted_boxes = [t.predict() for t in active_tracks]

        # 2. Split detections
        det_high: list[PersonDetection] = []
        det_low: list[PersonDetection] = []
        for det in detections:
            if det.confidence >= self._config.high_thresh:
                det_high.append(det)
            elif det.confidence >= self._config.low_thresh:
                det_low.append(det)

        # 3. Association stage 1 (high confidence)
        matches_1, unmatched_det_high_idx, unmatched_trk_idx_1 = (
            match_detections_to_tracks(
                det_high,
                predicted_boxes,
                iou_threshold=self._config.iou_threshold,
            )
        )

        for det_idx, trk_idx in matches_1:
            active_tracks[trk_idx].update(det_high[det_idx], frame_id, timestamp)

        unmatched_tracks_1 = [active_tracks[i] for i in unmatched_trk_idx_1]

        # 4. Association stage 2 (low confidence)
        if det_low and unmatched_tracks_1:
            unmatched_boxes_1 = [t.get_current_bbox() for t in unmatched_tracks_1]
            matches_2, unmatched_det_low_idx, unmatched_trk_idx_2 = (
                match_detections_to_tracks(
                    det_low,
                    unmatched_boxes_1,
                    iou_threshold=self._config.second_iou_threshold,
                )
            )
            for det_idx, trk_idx in matches_2:
                unmatched_tracks_1[trk_idx].update(det_low[det_idx], frame_id, timestamp)

            unmatched_tracks_2 = [unmatched_tracks_1[i] for i in unmatched_trk_idx_2]
        else:
            unmatched_tracks_2 = unmatched_tracks_1

        # 5. Mark remaining tracks as missed
        for trk in unmatched_tracks_2:
            trk.mark_missed(frame_id, timestamp)

        # 6. Initialize new tracks
        for det_idx in unmatched_det_high_idx:
            det = det_high[det_idx]
            if det.confidence >= self._config.new_track_thresh:
                if len(self._tracks) < self._config.max_tracks:
                    new_id = TrackId(self._next_id)
                    self._next_id += 1
                    new_track = TrackInternal(
                        track_id=new_id,
                        source_id=source_id,
                        detection=det,
                        frame_id=frame_id,
                        timestamp=timestamp,
                        min_hits=self._config.min_hits,
                        max_lost_frames=self._config.max_lost_frames,
                        history_size=self._config.history_size,
                    )
                    self._tracks[int(new_id)] = new_track

        # 7. Evict dead tracks
        dead_ids = [
            tid
            for tid, trk in self._tracks.items()
            if trk.track_state == TrackState.REMOVED
        ]
        for tid in dead_ids:
            del self._tracks[tid]

        # 8. Package output
        output_tracks = [
            trk.to_person_track()
            for trk in self._tracks.values()
            if trk.is_active
        ]

        update_ms = (time.perf_counter() - t0) * 1000.0

        return TrackingResult(
            frame_id=frame_id,
            timestamp=timestamp,
            source_id=source_id,
            tracks=output_tracks,
            tracker_name=self.tracker_name,
            update_ms=update_ms,
        )
