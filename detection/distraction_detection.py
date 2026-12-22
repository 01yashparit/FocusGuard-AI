"""Sustained looking-away detection from head-direction observations.

This module estimates observable head-pose deviation over time; it does not
claim to measure actual mental distraction or cognitive attention.
"""

from dataclasses import dataclass
from enum import Enum
import math
import time

from config import (
    DISTRACTION_DURATION_THRESHOLD,
    DISTRACTION_RECOVERY_DURATION,
)
from detection.head_pose import HeadDirection


class DistractionState(str, Enum):
    """Observable head-orientation distraction states."""

    NORMAL = "NORMAL"
    DISTRACTED = "DISTRACTED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class DistractionResult:
    """Per-frame output from DistractionDetector."""

    state: DistractionState
    direction: HeadDirection
    looking_away_duration: float
    reason: str


class DistractionDetector:
    """Detect sustained looking-away behaviour with recovery confirmation."""

    def __init__(
        self,
        distraction_duration_threshold: float = DISTRACTION_DURATION_THRESHOLD,
        distraction_recovery_duration: float = DISTRACTION_RECOVERY_DURATION,
    ) -> None:
        if distraction_duration_threshold <= 0.0:
            raise ValueError("distraction_duration_threshold must be greater than zero")
        if distraction_recovery_duration < 0.0:
            raise ValueError("distraction_recovery_duration must be non-negative")

        self.distraction_duration_threshold = distraction_duration_threshold
        self.distraction_recovery_duration = distraction_recovery_duration

        self._state = DistractionState.UNKNOWN
        self._away_since: float | None = None
        self._forward_since: float | None = None
        self._last_timestamp: float | None = None

    @property
    def state(self) -> DistractionState:
        """Current distraction-detection state."""
        return self._state

    def update(
        self,
        head_direction: HeadDirection,
        *,
        timestamp: float | None = None,
    ) -> DistractionResult:
        """Update looking-away duration and state from head direction."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(now):
            self._away_since = None
            self._forward_since = None
            self._state = DistractionState.UNKNOWN
            return DistractionResult(
                state=DistractionState.UNKNOWN,
                direction=head_direction,
                looking_away_duration=0.0,
                reason="Invalid timestamp received.",
            )

        if self._last_timestamp is not None and now < self._last_timestamp:
            now = self._last_timestamp
        self._last_timestamp = now

        if head_direction == HeadDirection.UNKNOWN:
            self._away_since = None
            self._forward_since = None
            self._state = DistractionState.UNKNOWN
            return DistractionResult(
                state=DistractionState.UNKNOWN,
                direction=HeadDirection.UNKNOWN,
                looking_away_duration=0.0,
                reason="Head pose unavailable.",
            )

        if head_direction != HeadDirection.FORWARD:
            self._forward_since = None
            if self._away_since is None:
                self._away_since = now
            away_duration = max(0.0, now - self._away_since)

            if away_duration >= self.distraction_duration_threshold:
                self._state = DistractionState.DISTRACTED
                reason = (
                    f"Sustained {head_direction.value} ({away_duration:.2f}s >= "
                    f"{self.distraction_duration_threshold:.2f}s)"
                )
            elif self._state == DistractionState.DISTRACTED:
                reason = f"Head remains away ({head_direction.value})."
            else:
                self._state = DistractionState.NORMAL
                reason = (
                    f"Brief head movement ({head_direction.value}, "
                    f"{away_duration:.2f}s)"
                )

            return DistractionResult(
                state=self._state,
                direction=head_direction,
                looking_away_duration=away_duration,
                reason=reason,
            )

        # HeadDirection.FORWARD
        self._away_since = None
        if self._forward_since is None:
            self._forward_since = now
        forward_duration = max(0.0, now - self._forward_since)

        if self._state == DistractionState.DISTRACTED:
            if forward_duration >= self.distraction_recovery_duration:
                self._state = DistractionState.NORMAL
                reason = "Recovered to neutral head direction."
            else:
                reason = (
                    f"Awaiting recovery confirmation ({forward_duration:.2f}s / "
                    f"{self.distraction_recovery_duration:.2f}s)"
                )
        else:
            self._state = DistractionState.NORMAL
            reason = "Head within neutral range."

        return DistractionResult(
            state=self._state,
            direction=HeadDirection.FORWARD,
            looking_away_duration=0.0,
            reason=reason,
        )

    def reset(self) -> None:
        """Reset state and timers."""
        self._state = DistractionState.UNKNOWN
        self._away_since = None
        self._forward_since = None
        self._last_timestamp = None
