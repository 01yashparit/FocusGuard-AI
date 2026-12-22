"""Behavioural drowsiness estimation from sustained and repeated eye closures.

This module provides observable-behaviour estimation only; it does not perform
medical diagnosis of sleep disorders, fatigue, or health conditions.
"""

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
import time

from config import (
    DROWSINESS_ANALYSIS_WINDOW,
    DROWSINESS_CLOSURE_THRESHOLD,
    MAX_BLINK_DURATION,
    RECOVERY_CONFIRMATION_DURATION,
    REPEATED_CLOSURE_THRESHOLD,
)
from detection.blink_detection import BlinkDetectionResult
from detection.eye_tracking import EyeState


class DrowsinessState(str, Enum):
    """Observable drowsiness-estimation states."""

    NORMAL = "NORMAL"
    POSSIBLE_DROWSINESS = "POSSIBLE_DROWSINESS"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class ProlongedClosureEvent:
    """Recorded eye-closure event exceeding normal blink duration."""

    start_timestamp: float
    end_timestamp: float
    duration: float


@dataclass(frozen=True)
class BlinkPatternAnalysis:
    """Summary of Phase 3 blink statistics treated as supporting evidence."""

    blink_count: int
    average_blink_duration: float | None
    last_blink_duration: float | None
    is_supporting_evidence: bool
    note: str


@dataclass(frozen=True)
class DrowsinessResult:
    """Per-frame output from DrowsinessDetector."""

    state: DrowsinessState
    current_closure_duration: float
    prolonged_closure_count: int
    average_prolonged_closure_duration: float | None
    max_prolonged_closure_duration: float | None
    blink_pattern: BlinkPatternAnalysis
    reason: str


class DrowsinessDetector:
    """Estimate possible drowsiness from eye-closure timing and blink patterns."""

    def __init__(
        self,
        drowsiness_closure_threshold: float = DROWSINESS_CLOSURE_THRESHOLD,
        drowsiness_analysis_window: float = DROWSINESS_ANALYSIS_WINDOW,
        repeated_closure_threshold: int = REPEATED_CLOSURE_THRESHOLD,
        recovery_confirmation_duration: float = RECOVERY_CONFIRMATION_DURATION,
        max_blink_duration: float = MAX_BLINK_DURATION,
    ) -> None:
        if drowsiness_closure_threshold <= 0.0:
            raise ValueError("drowsiness_closure_threshold must be greater than zero")
        if drowsiness_analysis_window <= 0.0:
            raise ValueError("drowsiness_analysis_window must be greater than zero")
        if repeated_closure_threshold < 1:
            raise ValueError("repeated_closure_threshold must be at least 1")
        if recovery_confirmation_duration < 0.0:
            raise ValueError("recovery_confirmation_duration must be non-negative")
        if max_blink_duration <= 0.0:
            raise ValueError("max_blink_duration must be greater than zero")

        self.drowsiness_closure_threshold = drowsiness_closure_threshold
        self.drowsiness_analysis_window = drowsiness_analysis_window
        self.repeated_closure_threshold = repeated_closure_threshold
        self.recovery_confirmation_duration = recovery_confirmation_duration
        self.max_blink_duration = max_blink_duration

        self._state = DrowsinessState.UNKNOWN
        self._closure_start_time: float | None = None
        self._open_since: float | None = None
        self._last_timestamp: float | None = None
        self._prolonged_closures: deque[ProlongedClosureEvent] = deque()

    def get_drowsiness_state(self) -> DrowsinessState:
        """Return the current drowsiness-estimation state."""
        return self._state

    def calculate_closure_duration(self, timestamp: float | None = None) -> float:
        """Return elapsed continuous eye-closure duration in seconds."""
        if self._closure_start_time is None:
            return 0.0
        now = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(now):
            return 0.0
        return max(0.0, now - self._closure_start_time)

    def analyze_blink_pattern(
        self, blink_result: BlinkDetectionResult | None = None
    ) -> BlinkPatternAnalysis:
        """Summarize Phase 3 blink statistics as supporting evidence only."""
        if blink_result is None:
            return BlinkPatternAnalysis(
                blink_count=0,
                average_blink_duration=None,
                last_blink_duration=None,
                is_supporting_evidence=False,
                note="No blink statistics available.",
            )

        avg = blink_result.average_blink_duration
        slow_threshold = self.max_blink_duration * 0.7
        if avg is not None and math.isfinite(avg) and avg >= slow_threshold:
            return BlinkPatternAnalysis(
                blink_count=blink_result.blink_count,
                average_blink_duration=avg,
                last_blink_duration=blink_result.last_blink_duration,
                is_supporting_evidence=True,
                note="Average blink duration is near the upper normal range (supporting evidence only).",
            )

        return BlinkPatternAnalysis(
            blink_count=blink_result.blink_count,
            average_blink_duration=avg,
            last_blink_duration=blink_result.last_blink_duration,
            is_supporting_evidence=False,
            note="Blink pattern within normal reference bounds.",
        )

    def update(
        self,
        eye_state: EyeState,
        *,
        ear: float | None = None,
        blink_result: BlinkDetectionResult | None = None,
        timestamp: float | None = None,
    ) -> DrowsinessResult:
        """Update drowsiness estimation from the latest eye observation."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        blink_pattern = self.analyze_blink_pattern(blink_result)

        if not math.isfinite(now):
            self._closure_start_time = None
            self._open_since = None
            self._state = DrowsinessState.UNKNOWN
            return self._build_result(
                current_closure_duration=0.0,
                blink_pattern=blink_pattern,
                reason="Invalid timestamp received.",
            )

        if self._last_timestamp is not None and now < self._last_timestamp:
            now = self._last_timestamp
        self._last_timestamp = now

        self._prune_expired_events(now)

        if ear is not None and not math.isfinite(float(ear)):
            eye_state = EyeState.UNKNOWN

        if eye_state == EyeState.UNKNOWN:
            self._closure_start_time = None
            self._open_since = None
            self._state = DrowsinessState.UNKNOWN
            return self._build_result(
                current_closure_duration=0.0,
                blink_pattern=blink_pattern,
                reason="Missing face or invalid EAR measurement.",
            )

        if eye_state == EyeState.CLOSED:
            self._open_since = None
            if self._closure_start_time is None:
                self._closure_start_time = now
            closure_duration = self.calculate_closure_duration(now)

            if closure_duration >= self.drowsiness_closure_threshold:
                self._state = DrowsinessState.POSSIBLE_DROWSINESS
                reason = (
                    f"Sustained eye closure ({closure_duration:.2f}s >= "
                    f"{self.drowsiness_closure_threshold:.2f}s)"
                )
            elif len(self._prolonged_closures) >= self.repeated_closure_threshold:
                self._state = DrowsinessState.POSSIBLE_DROWSINESS
                reason = (
                    f"Repeated prolonged closures ({len(self._prolonged_closures)} "
                    f"within {self.drowsiness_analysis_window:.0f}s)"
                )
            elif self._state == DrowsinessState.POSSIBLE_DROWSINESS:
                reason = "Eyes remain closed following possible drowsiness."
            else:
                self._state = DrowsinessState.NORMAL
                reason = "Brief eye closure below drowsiness threshold."

            return self._build_result(
                current_closure_duration=closure_duration,
                blink_pattern=blink_pattern,
                reason=reason,
            )

        # EyeState.OPEN
        if self._closure_start_time is not None:
            closed_duration = max(0.0, now - self._closure_start_time)
            if closed_duration > self.max_blink_duration:
                self._prolonged_closures.append(
                    ProlongedClosureEvent(
                        start_timestamp=self._closure_start_time,
                        end_timestamp=now,
                        duration=closed_duration,
                    )
                )
            self._closure_start_time = None

        if self._open_since is None:
            self._open_since = now

        open_duration = max(0.0, now - self._open_since)
        if self._state == DrowsinessState.POSSIBLE_DROWSINESS:
            if open_duration >= self.recovery_confirmation_duration:
                self._state = DrowsinessState.NORMAL
                reason = "Recovered after confirmed eye reopening."
            else:
                reason = (
                    f"Awaiting recovery confirmation ({open_duration:.2f}s / "
                    f"{self.recovery_confirmation_duration:.2f}s)"
                )
        else:
            self._state = DrowsinessState.NORMAL
            reason = "Eyes open."

        return self._build_result(
            current_closure_duration=0.0,
            blink_pattern=blink_pattern,
            reason=reason,
        )

    def reset(self) -> None:
        """Reset state, timers, and rolling prolonged-closure history."""
        self._state = DrowsinessState.UNKNOWN
        self._closure_start_time = None
        self._open_since = None
        self._last_timestamp = None
        self._prolonged_closures.clear()

    def _prune_expired_events(self, now: float) -> None:
        while (
            self._prolonged_closures
            and (now - self._prolonged_closures[0].end_timestamp)
            > self.drowsiness_analysis_window
        ):
            self._prolonged_closures.popleft()

    def _build_result(
        self,
        *,
        current_closure_duration: float,
        blink_pattern: BlinkPatternAnalysis,
        reason: str,
    ) -> DrowsinessResult:
        count = len(self._prolonged_closures)
        if count > 0:
            durations = [event.duration for event in self._prolonged_closures]
            avg_duration: float | None = sum(durations) / count
            max_duration: float | None = max(durations)
        else:
            avg_duration = None
            max_duration = None

        return DrowsinessResult(
            state=self._state,
            current_closure_duration=current_closure_duration,
            prolonged_closure_count=count,
            average_prolonged_closure_duration=avg_duration,
            max_prolonged_closure_duration=max_duration,
            blink_pattern=blink_pattern,
            reason=reason,
        )
