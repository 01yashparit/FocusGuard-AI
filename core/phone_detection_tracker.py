"""Temporal validation for mobile phone detections."""

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
import time

from config import PHONE_CONFIRMATION_RATIO, PHONE_HISTORY_WINDOW


class PhoneTrackingState(str, Enum):
    """Temporally validated phone-presence states."""

    PHONE_DETECTED = "PHONE_DETECTED"
    NOT_DETECTED = "NOT_DETECTED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class PhoneTrackingResult:
    """Output from PhoneDetectionTracker."""

    state: PhoneTrackingState
    confirmation_ratio: float
    detection_duration: float
    sample_count: int
    reason: str


class PhoneDetectionTracker:
    """Validate repeated phone detections across a rolling time window."""

    def __init__(
        self,
        history_window: float = PHONE_HISTORY_WINDOW,
        confirmation_ratio: float = PHONE_CONFIRMATION_RATIO,
    ) -> None:
        if history_window <= 0.0:
            raise ValueError("history_window must be greater than zero")
        if not 0.0 < confirmation_ratio <= 1.0:
            raise ValueError("confirmation_ratio must be in (0.0, 1.0]")

        self.history_window = history_window
        self.confirmation_ratio = confirmation_ratio

        self._history: deque[tuple[float, bool]] = deque()
        self._state = PhoneTrackingState.UNKNOWN
        self._detected_since: float | None = None
        self._last_timestamp: float | None = None

    @property
    def state(self) -> PhoneTrackingState:
        """Current validated phone-tracking state."""
        return self._state

    def update(
        self,
        phone_detected: bool | None,
        *,
        timestamp: float | None = None,
    ) -> PhoneTrackingResult:
        """Add an observation and return the validated phone-presence state."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(now):
            self.reset()
            return PhoneTrackingResult(
                state=PhoneTrackingState.UNKNOWN,
                confirmation_ratio=0.0,
                detection_duration=0.0,
                sample_count=0,
                reason="Invalid timestamp received.",
            )

        if self._last_timestamp is not None and now < self._last_timestamp:
            now = self._last_timestamp
        self._last_timestamp = now

        if phone_detected is None:
            self._history.clear()
            self._detected_since = None
            self._state = PhoneTrackingState.UNKNOWN
            return PhoneTrackingResult(
                state=PhoneTrackingState.UNKNOWN,
                confirmation_ratio=0.0,
                detection_duration=0.0,
                sample_count=0,
                reason="Phone detection observation unavailable.",
            )

        self._history.append((now, bool(phone_detected)))
        self._prune_expired(now)

        sample_count = len(self._history)
        positive_count = sum(1 for _, detected in self._history if detected)
        ratio = positive_count / sample_count if sample_count > 0 else 0.0

        if ratio >= self.confirmation_ratio:
            if self._detected_since is None:
                self._detected_since = now
            self._state = PhoneTrackingState.PHONE_DETECTED
            duration = max(0.0, now - self._detected_since)
            reason = (
                f"Phone detected in {positive_count}/{sample_count} samples "
                f"({ratio * 100:.0f}% >= {self.confirmation_ratio * 100:.0f}%)."
            )
        else:
            self._detected_since = None
            self._state = PhoneTrackingState.NOT_DETECTED
            duration = 0.0
            reason = (
                f"Phone not confirmed ({positive_count}/{sample_count} samples, "
                f"{ratio * 100:.0f}%)."
            )

        return PhoneTrackingResult(
            state=self._state,
            confirmation_ratio=ratio,
            detection_duration=duration,
            sample_count=sample_count,
            reason=reason,
        )

    def reset(self) -> None:
        """Clear rolling history, state, and timers."""
        self._history.clear()
        self._state = PhoneTrackingState.UNKNOWN
        self._detected_since = None
        self._last_timestamp = None

    def _prune_expired(self, now: float) -> None:
        while self._history and (now - self._history[0][0]) > self.history_window:
            self._history.popleft()
