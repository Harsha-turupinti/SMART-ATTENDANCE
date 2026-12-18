"""Unit tests for Phase 6 TemporalBuffer."""

from datetime import datetime, timedelta, timezone
import threading
import pytest

from app.core.contracts import BoundingBox, TemporalObservationEntry
from app.core.types import PadDecision, TrackId
from app.temporal.buffer import TemporalBuffer


def _make_entry(
    track_id: int = 1,
    frame_id: int = 0,
    timestamp: datetime = None,
    cx: float = 100.0,
    cy: float = 100.0,
    size: float = 50.0,
    yaw: float = 0.0,
    pitch: float = 0.0,
    pad_score: float = 0.85,
    pad_decision: PadDecision = PadDecision.BONA_FIDE,
) -> TemporalObservationEntry:
    ts = timestamp or datetime.now(timezone.utc)
    bbox = BoundingBox(
        x1=cx - size / 2,
        y1=cy - size / 2,
        x2=cx + size / 2,
        y2=cy + size / 2,
    )
    return TemporalObservationEntry(
        track_id=TrackId(track_id),
        frame_id=frame_id,
        timestamp=ts,
        face_bbox=bbox,
        detection_confidence=0.95,
        yaw=yaw,
        pitch=pitch,
        quality_score=0.8,
        quality_usable=True,
        passive_pad_score=pad_score,
        passive_pad_decision=pad_decision,
    )


class TestTemporalBuffer:
    def test_buffer_initialization(self) -> None:
        buf = TemporalBuffer(window_duration_seconds=4.0, max_observations=50)
        assert buf.window_duration_seconds == 4.0
        assert buf.max_observations == 50
        assert len(buf.active_track_ids()) == 0

    def test_add_observation_and_compute_deltas(self) -> None:
        buf = TemporalBuffer(window_duration_seconds=3.0, max_observations=90)
        t0 = datetime(2026, 9, 10, 10, 0, 0, tzinfo=timezone.utc)
        t1 = t0 + timedelta(milliseconds=100)

        e0 = _make_entry(track_id=1, frame_id=0, timestamp=t0, cx=100.0, cy=100.0, yaw=0.0)
        added0 = buf.add_observation(e0)
        assert added0.bbox_displacement_px == 0.0

        e1 = _make_entry(track_id=1, frame_id=1, timestamp=t1, cx=103.0, cy=104.0, yaw=2.0)
        added1 = buf.add_observation(e1)
        assert pytest.approx(added1.bbox_displacement_px, 0.01) == 5.0  # sqrt(3^2 + 4^2) = 5
        assert pytest.approx(added1.pose_delta_yaw, 0.01) == 2.0
        assert pytest.approx(added1.frame_interval_ms, 0.1) == 100.0

    def test_max_observations_cap(self) -> None:
        buf = TemporalBuffer(window_duration_seconds=10.0, max_observations=15)
        t0 = datetime(2026, 9, 10, 10, 0, 0, tzinfo=timezone.utc)

        for i in range(25):
            e = _make_entry(track_id=1, frame_id=i, timestamp=t0 + timedelta(milliseconds=i * 50))
            buf.add_observation(e)

        window = buf.get_window(TrackId(1))
        assert len(window) == 15
        assert window[-1].frame_id == 24
        assert window[0].frame_id == 10

    def test_window_duration_ttl_pruning(self) -> None:
        buf = TemporalBuffer(window_duration_seconds=2.0, max_observations=90)
        t0 = datetime(2026, 9, 10, 10, 0, 0, tzinfo=timezone.utc)

        # Add 5 entries spanning 4 seconds (1 per second)
        for i in range(5):
            e = _make_entry(track_id=1, frame_id=i, timestamp=t0 + timedelta(seconds=i))
            buf.add_observation(e)

        window = buf.get_window(TrackId(1))
        # At i=4, oldest entry within 2.0s is i=2 (age = 2s), i=3, i=4
        assert len(window) == 3
        assert [e.frame_id for e in window] == [2, 3, 4]

    def test_multi_track_isolation(self) -> None:
        buf = TemporalBuffer(window_duration_seconds=3.0, max_observations=50)
        t0 = datetime(2026, 9, 10, 10, 0, 0, tzinfo=timezone.utc)

        e_t1 = _make_entry(track_id=1, frame_id=0, timestamp=t0, cx=50.0)
        e_t2 = _make_entry(track_id=2, frame_id=0, timestamp=t0, cx=200.0)

        buf.add_observation(e_t1)
        buf.add_observation(e_t2)

        w1 = buf.get_window(TrackId(1))
        w2 = buf.get_window(TrackId(2))

        assert len(w1) == 1
        assert len(w2) == 1
        assert w1[0].track_id == TrackId(1)
        assert w2[0].track_id == TrackId(2)
        assert buf.active_track_ids() == {TrackId(1), TrackId(2)}

    def test_expire_track(self) -> None:
        buf = TemporalBuffer()
        buf.add_observation(_make_entry(track_id=1))
        buf.add_observation(_make_entry(track_id=2))

        assert buf.active_track_ids() == {TrackId(1), TrackId(2)}

        buf.expire_track(TrackId(1))
        assert buf.active_track_ids() == {TrackId(2)}
        assert len(buf.get_window(TrackId(1))) == 0
        assert len(buf.get_window(TrackId(2))) == 1

    def test_get_track_duration(self) -> None:
        buf = TemporalBuffer(window_duration_seconds=5.0)
        t0 = datetime(2026, 9, 10, 10, 0, 0, tzinfo=timezone.utc)

        assert buf.get_track_duration(TrackId(1)) == 0.0

        buf.add_observation(_make_entry(track_id=1, timestamp=t0))
        assert buf.get_track_duration(TrackId(1)) == 0.0

        buf.add_observation(_make_entry(track_id=1, timestamp=t0 + timedelta(seconds=2.5)))
        assert pytest.approx(buf.get_track_duration(TrackId(1)), 0.01) == 2.5

    def test_thread_safety(self) -> None:
        buf = TemporalBuffer(window_duration_seconds=5.0, max_observations=100)
        t0 = datetime(2026, 9, 10, 10, 0, 0, tzinfo=timezone.utc)
        errors = []

        def worker(tid: int):
            try:
                for i in range(50):
                    e = _make_entry(track_id=tid, frame_id=i, timestamp=t0 + timedelta(milliseconds=i * 20))
                    buf.add_observation(e)
                    _ = buf.get_window(TrackId(tid))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(tid,)) for tid in range(1, 5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert len(buf.active_track_ids()) == 4
