"""Unit tests for adaptive face processing scheduler and track face cache."""

import time
from datetime import datetime, timezone

import pytest

from app.core.contracts import BoundingBox, FaceObservation, FaceQualityResult, PersonTrack
from app.core.types import FaceQualityLevel, TrackState
from app.face.scheduler import FaceProcessingScheduler, TrackFaceCache


def _make_sample_obs_and_quality(track_id: int, score: float, usable: bool = True):
    bbox = BoundingBox(x1=100, y1=100, x2=200, y2=200)
    q = FaceQualityResult(
        score=score,
        level=FaceQualityLevel.from_score(score),
        is_usable=usable,
    )
    obs = FaceObservation(
        track_id=track_id,
        frame_id=1,
        timestamp=datetime.now(timezone.utc),
        bbox=bbox,
        confidence=0.95,
        quality=q,
    )
    return obs, q


def test_track_face_cache_add_and_get_best():
    cache = TrackFaceCache(max_observations_per_track=5)
    # Add observations with varying scores
    obs1, q1 = _make_sample_obs_and_quality(track_id=10, score=0.6)
    obs2, q2 = _make_sample_obs_and_quality(track_id=10, score=0.9)
    obs3, q3 = _make_sample_obs_and_quality(track_id=10, score=0.8)

    cache.add(10, obs1, q1)
    cache.add(10, obs2, q2)
    cache.add(10, obs3, q3)

    best = cache.get_best(10, top_k=2)
    assert len(best) == 2
    # Highest score first
    assert best[0][1].overall_score == 0.9
    assert best[1][1].overall_score == 0.8
    assert cache.count_usable(10) == 3


def test_track_face_cache_bounded_size():
    cache = TrackFaceCache(max_observations_per_track=3)
    for i in range(10):
        obs, q = _make_sample_obs_and_quality(track_id=5, score=0.5 + i * 0.04)
        cache.add(5, obs, q)

    all_cached = cache.get_best(5, top_k=10)
    assert len(all_cached) == 3
    # Kept top 3 scores
    assert all_cached[0][1].overall_score >= 0.8


def test_track_face_cache_pruning():
    cache = TrackFaceCache()
    obs, q = _make_sample_obs_and_quality(track_id=1, score=0.8)
    cache.add(1, obs, q)
    # Simulate stale timestamp
    cache._last_seen[1] = time.time() - 100.0

    # Prune with active set not containing track 1
    cache.prune_stale(active_track_ids={2, 3}, ttl_seconds=50.0)
    assert cache.count_usable(1) == 0


def test_scheduler_adaptive_cadence():
    scheduler = FaceProcessingScheduler(
        base_interval_frames=2,
        throttled_interval_frames=10,
        target_usable_count=3,
    )
    track = PersonTrack(
        track_id=1,
        bbox=BoundingBox(x1=100, y1=100, x2=200, y2=400),
        track_state=TrackState.CONFIRMED,
    )

    # Frame 0: First encounter -> must process
    assert scheduler.should_process(track, current_frame_id=0) is True
    scheduler.record_processed(1, frame_id=0)

    # Frame 1: 1 frame elapsed < base_interval (2) -> skip
    assert scheduler.should_process(track, current_frame_id=1) is False

    # Frame 2: 2 frames elapsed >= base_interval (2) -> process
    assert scheduler.should_process(track, current_frame_id=2) is True
    scheduler.record_processed(1, frame_id=2)

    # Now add 3 usable observations to cache
    for s in [0.8, 0.85, 0.9]:
        obs, q = _make_sample_obs_and_quality(track_id=1, score=s, usable=True)
        scheduler.cache.add(1, obs, q)

    # Frame 4: 2 frames elapsed < throttled_interval (10) -> throttled!
    assert scheduler.should_process(track, current_frame_id=4) is False

    # Frame 12: 10 frames elapsed >= throttled_interval (10) -> process for refresh
    assert scheduler.should_process(track, current_frame_id=12) is True
