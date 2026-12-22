"""Timestamp-based temporal validation to stabilize state transitions."""

from dataclasses import dataclass
import math
import time
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class ValidationResult(Generic[T]):
    """Output from TemporalValidator for the current frame."""

    state: T
    raw_state: T
    since: float | None
    pending_state: T | None
    pending_duration: float


class TemporalValidator(Generic[T]):
    """Confirm candidate state transitions and recoveries using elapsed time."""

    def __init__(
        self,
        *,
        initial_state: T,
        normal_state: T,
        unknown_state: T,
        confirmation_duration: float = 1.0,
        recovery_duration: float = 1.0,
    ) -> None:
        if confirmation_duration < 0.0:
            raise ValueError("confirmation_duration must be non-negative")
        if recovery_duration < 0.0:
            raise ValueError("recovery_duration must be non-negative")

        self._initial_state = initial_state
        self._normal_state = normal_state
        self._unknown_state = unknown_state
        self.confirmation_duration = confirmation_duration
        self.recovery_duration = recovery_duration

        self._current_state: T = initial_state
        self._current_since: float | None = None
        self._pending_state: T | None = None
        self._pending_since: float | None = None
        self._last_timestamp: float | None = None

    @property
    def current_state(self) -> T:
        """Currently confirmed stable state."""
        return self._current_state

    @property
    def current_since(self) -> float | None:
        """Timestamp when the current confirmed state began."""
        return self._current_since

    def update(
        self,
        raw_state: T,
        *,
        timestamp: float | None = None,
    ) -> ValidationResult[T]:
        """Validate a raw candidate state against confirmation/recovery windows."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(now):
            self._current_state = self._unknown_state
            self._current_since = None
            self._pending_state = None
            self._pending_since = None
            return ValidationResult(
                state=self._unknown_state,
                raw_state=raw_state,
                since=None,
                pending_state=None,
                pending_duration=0.0,
            )

        if self._last_timestamp is not None and now < self._last_timestamp:
            now = self._last_timestamp
        self._last_timestamp = now

        if self._current_since is None:
            self._current_since = now

        if raw_state == self._current_state:
            self._pending_state = None
            self._pending_since = None
            return ValidationResult(
                state=self._current_state,
                raw_state=raw_state,
                since=self._current_since,
                pending_state=None,
                pending_duration=0.0,
            )

        # Returning from an alert/non-normal state to normal uses recovery_duration.
        if (
            raw_state == self._normal_state
            and self._current_state not in (self._normal_state, self._unknown_state)
        ):
            required = self.recovery_duration
        else:
            required = self.confirmation_duration

        if self._pending_state != raw_state:
            self._pending_state = raw_state
            self._pending_since = now

        elapsed = (
            max(0.0, now - self._pending_since)
            if self._pending_since is not None
            else 0.0
        )

        if elapsed >= required:
            self._current_state = raw_state
            self._current_since = now
            self._pending_state = None
            self._pending_since = None
            return ValidationResult(
                state=self._current_state,
                raw_state=raw_state,
                since=self._current_since,
                pending_state=None,
                pending_duration=0.0,
            )

        return ValidationResult(
            state=self._current_state,
            raw_state=raw_state,
            since=self._current_since,
            pending_state=self._pending_state,
            pending_duration=elapsed,
        )

    def reset(self) -> None:
        """Reset validator back to its initial state."""
        self._current_state = self._initial_state
        self._current_since = None
        self._pending_state = None
        self._pending_since = None
        self._last_timestamp = None
