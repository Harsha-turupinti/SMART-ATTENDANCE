"""Unit tests for LatestFaceBuffer single-slot thread-safe buffer."""

from datetime import datetime, timezone

import pytest

from app.core.contracts import FaceAnalysisResult
from app.face.buffer import LatestFaceBuffer


def _make_result(frame_id: int) -> FaceAnalysisResult:
    return FaceAnalysisResult(
        frame_id=frame_id,
        timestamp=datetime.now(timezone.utc),
    )


def test_buffer_put_get():
    buf = LatestFaceBuffer()
    assert buf.is_empty is True
    assert buf.capacity == 1

    r1 = _make_result(1)
    buf.put(r1)
    assert buf.is_empty is False
    assert buf.has_new_result is True

    got = buf.get(timeout=0.1)
    assert got is not None
    assert got.frame_id == 1
    assert buf.has_new_result is False
    assert buf.total_consumed == 1


def test_buffer_overwrite_drop():
    buf = LatestFaceBuffer()
    buf.put(_make_result(1))
    buf.put(_make_result(2))
    buf.put(_make_result(3))

    assert buf.total_put == 3
    assert buf.total_dropped == 2

    latest = buf.get()
    assert latest is not None
    assert latest.frame_id == 3


def test_buffer_close():
    buf = LatestFaceBuffer()
    buf.close()
    assert buf.is_closed is True
    assert buf.put(_make_result(1)) is False
    assert buf.get(timeout=0.01) is None
