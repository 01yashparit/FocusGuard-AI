"""Session lifecycle tracking and duration accumulation."""

from datetime import datetime, timezone
import math

from core.behaviour_engine import BehaviourState
from database.session_repository import SessionRecord


class SessionService:
    """Track time spent in each behaviour state and event counts for one session."""

    def __init__(self) -> None:
        self._active = False
        self._started_at_iso: str | None = None
        self._last_timestamp: float | None = None
        self._last_state: BehaviourState | None = None
        self._durations: dict[BehaviourState, float] = {
            state: 0.0 for state in BehaviourState
        }
        self._event_counts: dict[BehaviourState, int] = {
            BehaviourState.DISTRACTED: 0,
            BehaviourState.POSSIBLE_DROWSINESS: 0,
            BehaviourState.PHONE_DETECTED: 0,
            BehaviourState.AWAY: 0,
        }
        self._blink_count = 0
        self._alert_count = 0

    @property
    def is_active(self) -> bool:
        """Whether a monitoring session is currently active."""
        return self._active

    @property
    def total_duration(self) -> float:
        """Total elapsed monitored duration in seconds."""
        return sum(self._durations.values())

    def start(self, timestamp: float) -> None:
        """Begin a new monitoring session and reset counters."""
        self.reset()
        self._active = True
        self._started_at_iso = datetime.now(timezone.utc).isoformat()
        self._last_timestamp = float(timestamp) if math.isfinite(timestamp) else None

    def record_state(
        self,
        state: BehaviourState,
        timestamp: float,
        *,
        blink_count: int = 0,
        alert_triggered: bool = False,
    ) -> None:
        """Accumulate elapsed time for the previous state and track transitions."""
        if not self._active or not math.isfinite(timestamp):
            return

        if self._last_timestamp is not None:
            dt = max(0.0, float(timestamp) - self._last_timestamp)
            if self._last_state is not None:
                self._durations[self._last_state] += dt
        self._last_timestamp = float(timestamp)

        if state != self._last_state and state in self._event_counts:
            self._event_counts[state] += 1
        self._last_state = state

        self._blink_count = max(self._blink_count, int(blink_count))
        if alert_triggered:
            self._alert_count += 1

    def stop(self, timestamp: float | None = None) -> SessionRecord:
        """Finalize the active session and return its SessionRecord."""
        if (
            self._active
            and timestamp is not None
            and math.isfinite(timestamp)
            and self._last_timestamp is not None
            and self._last_state is not None
        ):
            dt = max(0.0, float(timestamp) - self._last_timestamp)
            self._durations[self._last_state] += dt

        self._active = False
        ended_at = datetime.now(timezone.utc).isoformat()
        return self.build_record(ended_at=ended_at)

    def build_record(self, *, ended_at: str | None = None) -> SessionRecord:
        """Build a SessionRecord snapshot from accumulated counters."""
        focused = self._durations[BehaviourState.FOCUSED]
        distracted = self._durations[BehaviourState.DISTRACTED]
        drowsiness = self._durations[BehaviourState.POSSIBLE_DROWSINESS]
        phone = self._durations[BehaviourState.PHONE_DETECTED]
        away = self._durations[BehaviourState.AWAY]
        unknown = self._durations[BehaviourState.UNKNOWN]
        total = focused + distracted + drowsiness + phone + away + unknown
        valid_monitored = focused + distracted + drowsiness + phone + away

        focus_estimate = (
            (focused / valid_monitored) * 100.0
            if valid_monitored > 0.0
            else None
        )
        return SessionRecord(
            id=None,
            started_at=self._started_at_iso or datetime.now(timezone.utc).isoformat(),
            ended_at=ended_at,
            total_duration=total,
            focused_duration=focused,
            distracted_duration=distracted,
            drowsiness_duration=drowsiness,
            phone_duration=phone,
            away_duration=away,
            unknown_duration=unknown,
            blink_count=self._blink_count,
            distraction_events=self._event_counts[BehaviourState.DISTRACTED],
            drowsiness_events=self._event_counts[BehaviourState.POSSIBLE_DROWSINESS],
            phone_events=self._event_counts[BehaviourState.PHONE_DETECTED],
            away_events=self._event_counts[BehaviourState.AWAY],
            alert_count=self._alert_count,
            focus_estimate_pct=focus_estimate,
        )

    def reset(self) -> None:
        """Reset all accumulated durations and event counts."""
        self._active = False
        self._started_at_iso = None
        self._last_timestamp = None
        self._last_state = None
        self._durations = {state: 0.0 for state in BehaviourState}
        self._event_counts = {
            BehaviourState.DISTRACTED: 0,
            BehaviourState.POSSIBLE_DROWSINESS: 0,
            BehaviourState.PHONE_DETECTED: 0,
            BehaviourState.AWAY: 0,
        }
        self._blink_count = 0
        self._alert_count = 0
