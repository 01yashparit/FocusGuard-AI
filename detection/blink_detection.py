"""Timestamp-based blink detection from EyeTracker states."""

from dataclasses import dataclass
import math
import time

from config import MAX_BLINK_DURATION, MIN_BLINK_DURATION
from detection.eye_tracking import EyeState


@dataclass(frozen=True)
class BlinkDetectionResult:
    """Per-frame blink detection metrics."""

    blink_detected: bool
    blink_count: int
    last_blink_duration: float | None
    average_blink_duration: float | None
    current_closure_duration: float
    is_prolonged_closure: bool


class BlinkDetector:
    """Detect valid blinks from OPEN -> CLOSED -> OPEN eye-state transitions."""

    def __init__(
        self,
        min_blink_duration: float = MIN_BLINK_DURATION,
        max_blink_duration: float = MAX_BLINK_DURATION,
    ) -> None:
        if min_blink_duration <= 0.0:
            raise ValueError("min_blink_duration must be greater than zero")
        if max_blink_duration < min_blink_duration:
            raise ValueError(
                "max_blink_duration must be greater than or equal to min_blink_duration"
            )

        self.min_blink_duration = min_blink_duration
        self.max_blink_duration = max_blink_duration

        self._previous_state = EyeState.UNKNOWN
        self._closure_start_time: float | None = None
        self._last_timestamp: float | None = None
        self._blink_count = 0
        self._blink_durations: list[float] = []
        self._last_blink_duration: float | None = None

    @property
    def blink_count(self) -> int:
        """Total number of valid blinks recorded."""
        return self._blink_count

    @property
    def average_blink_duration(self) -> float | None:
        """Mean duration (seconds) of valid recorded blinks, or None."""
        if not self._blink_durations:
            return None
        return sum(self._blink_durations) / len(self._blink_durations)

    def update(
        self,
        eye_state: EyeState,
        timestamp: float | None = None,
    ) -> BlinkDetectionResult:
        """Process the current eye state at timestamp (seconds)."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(now):
            return self._build_result(
                blink_detected=False,
                current_closure_duration=0.0,
            )

        if self._last_timestamp is not None and now < self._last_timestamp:
            now = self._last_timestamp
        self._last_timestamp = now

        blink_detected = False
        current_closure_duration = 0.0

        if eye_state == EyeState.UNKNOWN:
            self._closure_start_time = None
        elif eye_state == EyeState.CLOSED:
            if (
                self._previous_state == EyeState.OPEN
                and self._closure_start_time is None
            ):
                self._closure_start_time = now
            if self._closure_start_time is not None:
                current_closure_duration = max(0.0, now - self._closure_start_time)
        elif eye_state == EyeState.OPEN:
            if (
                self._previous_state == EyeState.CLOSED
                and self._closure_start_time is not None
            ):
                duration = max(0.0, now - self._closure_start_time)
                self._closure_start_time = None
                if self.min_blink_duration <= duration <= self.max_blink_duration:
                    self._blink_count += 1
                    self._blink_durations.append(duration)
                    self._last_blink_duration = duration
                    blink_detected = True

        self._previous_state = eye_state
        return self._build_result(
            blink_detected=blink_detected,
            current_closure_duration=current_closure_duration,
        )

    def reset(self) -> None:
        """Clear blink counters and closure timing."""
        self._previous_state = EyeState.UNKNOWN
        self._closure_start_time = None
        self._last_timestamp = None
        self._blink_count = 0
        self._blink_durations.clear()
        self._last_blink_duration = None

    def _build_result(
        self,
        *,
        blink_detected: bool,
        current_closure_duration: float,
    ) -> BlinkDetectionResult:
        return BlinkDetectionResult(
            blink_detected=blink_detected,
            blink_count=self._blink_count,
            last_blink_duration=self._last_blink_duration,
            average_blink_duration=self.average_blink_duration,
            current_closure_duration=current_closure_duration,
            is_prolonged_closure=(
                current_closure_duration > self.max_blink_duration
            ),
        )
