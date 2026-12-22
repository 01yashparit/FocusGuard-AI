"""Structured per-frame observation records for the BehaviourEngine."""

from dataclasses import dataclass
from enum import Enum
import math

from core.phone_detection_tracker import PhoneTrackingState
from detection.distraction_detection import DistractionState
from detection.drowsiness_detection import DrowsinessState
from detection.eye_tracking import EyeState
from detection.head_pose import HeadDirection


class ObservationQuality(str, Enum):
    """Summary of evidence reliability for a single observation."""

    GOOD = "GOOD"
    POOR = "POOR"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True)
class Observation:
    """Combined per-frame output from all FocusGuard AI detection modules."""

    timestamp: float
    face_present: bool | None
    ear: float | None = None
    eye_state: EyeState = EyeState.UNKNOWN
    drowsiness_state: DrowsinessState = DrowsinessState.UNKNOWN
    head_direction: HeadDirection = HeadDirection.UNKNOWN
    distraction_state: DistractionState = DistractionState.UNKNOWN
    phone_state: PhoneTrackingState = PhoneTrackingState.UNKNOWN
    phone_confidence: float | None = None
    quality: ObservationQuality = ObservationQuality.GOOD


def build_observation(
    *,
    timestamp: float,
    face_present: bool | None,
    ear: float | None = None,
    eye_state: EyeState = EyeState.UNKNOWN,
    drowsiness_state: DrowsinessState = DrowsinessState.UNKNOWN,
    head_direction: HeadDirection = HeadDirection.UNKNOWN,
    distraction_state: DistractionState = DistractionState.UNKNOWN,
    phone_state: PhoneTrackingState = PhoneTrackingState.UNKNOWN,
    phone_confidence: float | None = None,
) -> Observation:
    """Construct an Observation and derive its overall evidence quality."""
    valid_ear = ear is None or math.isfinite(float(ear))
    valid_conf = phone_confidence is None or (
        math.isfinite(float(phone_confidence)) and 0.0 <= float(phone_confidence) <= 1.0
    )

    if not math.isfinite(float(timestamp)) or face_present is None:
        quality = ObservationQuality.UNAVAILABLE
    elif not valid_ear or not valid_conf:
        quality = ObservationQuality.POOR
    elif face_present and (
        drowsiness_state == DrowsinessState.UNKNOWN
        or distraction_state == DistractionState.UNKNOWN
    ):
        quality = ObservationQuality.POOR
    else:
        quality = ObservationQuality.GOOD

    return Observation(
        timestamp=float(timestamp),
        face_present=face_present,
        ear=float(ear) if (ear is not None and valid_ear) else None,
        eye_state=eye_state,
        drowsiness_state=drowsiness_state,
        head_direction=head_direction,
        distraction_state=distraction_state,
        phone_state=phone_state,
        phone_confidence=(
            float(phone_confidence)
            if (phone_confidence is not None and valid_conf)
            else None
        ),
        quality=quality,
    )
