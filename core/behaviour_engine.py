"""Central Behaviour Analysis Engine for FocusGuard AI.

Combines face, eye/drowsiness, head-pose/distraction, and phone observations
into stable, explainable observable-behaviour states without claiming to
measure actual cognitive attention.
"""

from dataclasses import dataclass
from enum import Enum
import math

from config import STATE_CONFIRMATION_DURATION, STATE_RECOVERY_DURATION
from core.observation import Observation, ObservationQuality
from core.phone_detection_tracker import PhoneTrackingState
from core.temporal_validator import TemporalValidator
from detection.distraction_detection import DistractionState
from detection.drowsiness_detection import DrowsinessState
from detection.eye_tracking import EyeState


class BehaviourState(str, Enum):
    """Top-level observable monitoring states."""

    FOCUSED = "FOCUSED"
    DISTRACTED = "DISTRACTED"
    POSSIBLE_DROWSINESS = "POSSIBLE_DROWSINESS"
    PHONE_DETECTED = "PHONE_DETECTED"
    AWAY = "AWAY"
    UNKNOWN = "UNKNOWN"


# Display priority order (1 = highest).
STATE_PRIORITY: tuple[BehaviourState, ...] = (
    BehaviourState.AWAY,
    BehaviourState.PHONE_DETECTED,
    BehaviourState.POSSIBLE_DROWSINESS,
    BehaviourState.DISTRACTED,
    BehaviourState.FOCUSED,
    BehaviourState.UNKNOWN,
)


@dataclass(frozen=True)
class BehaviourResult:
    """Structured output preserving both display state and raw evidence."""

    state: BehaviourState
    raw_state: BehaviourState
    reason: str
    since: float | None
    observation: Observation
    active_signals: tuple[BehaviourState, ...]


class BehaviourEngine:
    """Combine detection observations using priority rules and temporal validation."""

    def __init__(
        self,
        confirmation_duration: float = STATE_CONFIRMATION_DURATION,
        recovery_duration: float = STATE_RECOVERY_DURATION,
    ) -> None:
        self._validator = TemporalValidator[BehaviourState](
            initial_state=BehaviourState.UNKNOWN,
            normal_state=BehaviourState.FOCUSED,
            unknown_state=BehaviourState.UNKNOWN,
            confirmation_duration=confirmation_duration,
            recovery_duration=recovery_duration,
        )

    def get_current_state(self) -> BehaviourState:
        """Return the current temporally validated behaviour state."""
        return self._validator.current_state

    def analyse_observations(
        self, observation: Observation
    ) -> tuple[BehaviourState, ...]:
        """Collect all active observable signals without discarding lower-priority ones."""
        if not isinstance(observation, Observation):
            return (BehaviourState.UNKNOWN,)
        if (
            not math.isfinite(float(observation.timestamp))
            or observation.quality == ObservationQuality.UNAVAILABLE
            or observation.face_present is None
        ):
            return (BehaviourState.UNKNOWN,)

        signals: list[BehaviourState] = []

        if observation.face_present is False:
            signals.append(BehaviourState.AWAY)
        if observation.phone_state == PhoneTrackingState.PHONE_DETECTED:
            signals.append(BehaviourState.PHONE_DETECTED)
        if observation.drowsiness_state == DrowsinessState.POSSIBLE_DROWSINESS:
            signals.append(BehaviourState.POSSIBLE_DROWSINESS)
        if observation.distraction_state == DistractionState.DISTRACTED:
            signals.append(BehaviourState.DISTRACTED)

        if signals:
            return tuple(
                state for state in STATE_PRIORITY if state in signals
            )

        # Require reliable eye/drowsiness and distraction observations for FOCUSED.
        has_valid_focus_evidence = (
            observation.face_present is True
            and observation.eye_state == EyeState.OPEN
            and observation.drowsiness_state == DrowsinessState.NORMAL
            and observation.distraction_state == DistractionState.NORMAL
            and observation.phone_state != PhoneTrackingState.PHONE_DETECTED
            and observation.quality == ObservationQuality.GOOD
        )
        if has_valid_focus_evidence:
            return (BehaviourState.FOCUSED,)

        return (BehaviourState.UNKNOWN,)

    def determine_state(self, observation: Observation) -> tuple[BehaviourState, str]:
        """Select the highest-priority raw candidate state and explain why."""
        signals = self.analyse_observations(observation)
        top_state = signals[0]

        reasons = {
            BehaviourState.AWAY: "No face visible in the camera frame.",
            BehaviourState.PHONE_DETECTED: "Mobile phone detected repeatedly.",
            BehaviourState.POSSIBLE_DROWSINESS: "Sustained or repeated eye closure observed.",
            BehaviourState.DISTRACTED: "Sustained head orientation away from neutral range.",
            BehaviourState.FOCUSED: (
                "Observable posture indicators are within configured study range."
            ),
            BehaviourState.UNKNOWN: "Insufficient or conflicting observation evidence.",
        }
        return top_state, reasons[top_state]

    def update(
        self,
        observation: Observation,
        *,
        timestamp: float | None = None,
    ) -> BehaviourResult:
        """Analyse observation, validate over time, and return BehaviourResult."""
        signals = self.analyse_observations(observation)
        raw_state, reason = self.determine_state(observation)
        ts = observation.timestamp if timestamp is None else float(timestamp)

        validation = self._validator.update(raw_state, timestamp=ts)
        if validation.state != raw_state and validation.pending_state == raw_state:
            reason = (
                f"{reason} (confirming {raw_state.value}: "
                f"{validation.pending_duration:.2f}s)"
            )

        return BehaviourResult(
            state=validation.state,
            raw_state=raw_state,
            reason=reason,
            since=validation.since,
            observation=observation,
            active_signals=signals,
        )

    def reset(self) -> None:
        """Reset temporal validation back to UNKNOWN."""
        self._validator.reset()
