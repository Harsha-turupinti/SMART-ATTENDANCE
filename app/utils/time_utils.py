"""Time and timestamp utilities.

Provides consistent UTC timestamps and latency helpers used throughout
the pipeline and monitoring subsystems.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone


def utc_now() -> datetime:
    """Return the current UTC datetime (timezone-aware)."""
    return datetime.now(timezone.utc)


def monotonic_ms() -> float:
    """Return the current monotonic time in milliseconds.

    Useful for latency measurements that should not be affected by
    system clock adjustments.
    """
    return time.monotonic() * 1000.0


def elapsed_ms(start_mono_ms: float) -> float:
    """Calculate elapsed time in milliseconds from a monotonic start.

    Args:
        start_mono_ms: Start time from ``monotonic_ms()``.

    Returns:
        Elapsed time in milliseconds.
    """
    return monotonic_ms() - start_mono_ms


def timestamp_age_seconds(ts: datetime) -> float:
    """Calculate how many seconds ago a timestamp occurred.

    Args:
        ts: A timezone-aware datetime.

    Returns:
        Seconds elapsed since ``ts``. Returns 0 if ts is in the future.
    """
    delta = utc_now() - ts
    return max(0.0, delta.total_seconds())
