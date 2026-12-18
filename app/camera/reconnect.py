"""Reconnection policy architecture for cameras and streaming sources.

Provides an extensible foundation for handling network dropouts, temporary
disconnections, and retry policies for USB and future RTSP/IP cameras.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Optional

logger = logging.getLogger(__name__)


class ReconnectPolicy(ABC):
    """Abstract policy governing camera reconnection attempts."""

    @abstractmethod
    def should_retry(self) -> bool:
        """Whether another reconnection attempt should be made."""

    @abstractmethod
    def next_delay(self) -> Optional[float]:
        """Compute the delay in seconds before the next reconnection attempt.

        Returns:
            Seconds to wait, or None if retry limit reached.
        """

    @abstractmethod
    def record_attempt(self) -> None:
        """Record that a reconnection attempt was initiated."""

    @abstractmethod
    def record_success(self) -> None:
        """Record that a reconnection attempt succeeded."""

    @abstractmethod
    def record_failure(self) -> None:
        """Record that a reconnection attempt failed."""

    @abstractmethod
    def reset(self) -> None:
        """Reset internal attempt counter and state."""

    @property
    @abstractmethod
    def attempts_made(self) -> int:
        """Number of reconnection attempts made so far."""

    @property
    @abstractmethod
    def max_attempts(self) -> int:
        """Maximum allowed reconnection attempts."""


class ExponentialBackoffPolicy(ReconnectPolicy):
    """Exponential backoff with jitter and configurable ceilings.

    Computes delays as: min(base_delay * (factor ** attempts), max_delay).
    """

    def __init__(
        self,
        max_attempts: int = 5,
        base_delay_seconds: float = 1.0,
        max_delay_seconds: float = 30.0,
        backoff_factor: float = 2.0,
    ) -> None:
        self._max_attempts = max(0, max_attempts)
        self._base_delay = max(0.1, base_delay_seconds)
        self._max_delay = max(self._base_delay, max_delay_seconds)
        self._backoff_factor = max(1.0, backoff_factor)
        self._attempts: int = 0

    @property
    def attempts_made(self) -> int:
        return self._attempts

    @property
    def max_attempts(self) -> int:
        return self._max_attempts

    def should_retry(self) -> bool:
        return self._attempts < self._max_attempts

    def next_delay(self) -> Optional[float]:
        if not self.should_retry():
            return None
        delay = self._base_delay * (self._backoff_factor ** self._attempts)
        return min(delay, self._max_delay)

    def record_attempt(self) -> None:
        self._attempts += 1
        logger.info(
            "Reconnection attempt %d of %d (delay: %.1fs)",
            self._attempts,
            self._max_attempts,
            self.next_delay() or 0.0,
        )

    def record_success(self) -> None:
        logger.info("Camera reconnected successfully after %d attempts", self._attempts)
        self.reset()

    def record_failure(self) -> None:
        logger.warning(
            "Camera reconnection failed (attempt %d of %d)",
            self._attempts,
            self._max_attempts,
        )

    def reset(self) -> None:
        self._attempts = 0
