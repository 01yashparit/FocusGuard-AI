"""Eye tracking and Eye Aspect Ratio (EAR) calculation."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import math

import numpy as np

from config import EAR_CLOSED_THRESHOLD, EAR_OPEN_THRESHOLD
from detection.face_detection import LandmarkPoint
from detection.landmark_indices import (
    LEFT_EYE_EAR_INDICES,
    RIGHT_EYE_EAR_INDICES,
)

_MIN_HORIZONTAL_DISTANCE = 1e-6


class EyeState(str, Enum):
    """Classified eye-openness state."""

    OPEN = "OPEN"
    CLOSED = "CLOSED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class EyeTrackingResult:
    """Per-frame EAR measurements and classified eye state."""

    left_ear: float | None
    right_ear: float | None
    average_ear: float | None
    eye_state: EyeState


def calculate_ear(eye_points: Sequence[LandmarkPoint]) -> float | None:
    """Calculate Eye Aspect Ratio (EAR) from 6 ordered eye landmarks.

    Uses the standard Soukupova & Cech formula:
        EAR = (d(P2, P6) + d(P3, P5)) / (2 * d(P1, P4))
    """
    if len(eye_points) != 6:
        return None

    coords: list[tuple[float, float]] = []
    for pt in eye_points:
        if pt is None:
            return None
        x = float(pt.x)
        y = float(pt.y)
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        coords.append((x, y))

    pts = np.asarray(coords, dtype=np.float64)
    horizontal = float(np.linalg.norm(pts[0] - pts[3]))
    if horizontal <= _MIN_HORIZONTAL_DISTANCE:
        return None

    vertical_1 = float(np.linalg.norm(pts[1] - pts[5]))
    vertical_2 = float(np.linalg.norm(pts[2] - pts[4]))
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


class EyeTracker:
    """Compute left/right/average EAR and classify eye state with hysteresis."""

    def __init__(
        self,
        ear_closed_threshold: float = EAR_CLOSED_THRESHOLD,
        ear_open_threshold: float = EAR_OPEN_THRESHOLD,
    ) -> None:
        if ear_closed_threshold <= 0.0:
            raise ValueError("ear_closed_threshold must be greater than zero")
        if ear_open_threshold < ear_closed_threshold:
            raise ValueError(
                "ear_open_threshold must be greater than or equal to ear_closed_threshold"
            )

        self.ear_closed_threshold = ear_closed_threshold
        self.ear_open_threshold = ear_open_threshold
        self._last_eye_state = EyeState.UNKNOWN

    @property
    def last_eye_state(self) -> EyeState:
        """Most recent classified eye state."""
        return self._last_eye_state

    def update(
        self, landmarks: Sequence[LandmarkPoint] | None
    ) -> EyeTrackingResult:
        """Extract eye landmarks, compute EAR, and classify eye state."""
        if not landmarks:
            return self._unknown_result()

        max_required_idx = max(
            max(LEFT_EYE_EAR_INDICES), max(RIGHT_EYE_EAR_INDICES)
        )
        if len(landmarks) <= max_required_idx:
            return self._unknown_result()

        left_points = [landmarks[idx] for idx in LEFT_EYE_EAR_INDICES]
        right_points = [landmarks[idx] for idx in RIGHT_EYE_EAR_INDICES]

        left_ear = calculate_ear(left_points)
        right_ear = calculate_ear(right_points)

        if left_ear is None or right_ear is None:
            self._last_eye_state = EyeState.UNKNOWN
            return EyeTrackingResult(
                left_ear=left_ear,
                right_ear=right_ear,
                average_ear=None,
                eye_state=EyeState.UNKNOWN,
            )

        average_ear = (left_ear + right_ear) / 2.0
        eye_state = self._classify_ear(average_ear)
        self._last_eye_state = eye_state
        return EyeTrackingResult(
            left_ear=left_ear,
            right_ear=right_ear,
            average_ear=average_ear,
            eye_state=eye_state,
        )

    def reset(self) -> None:
        """Reset hysteresis state."""
        self._last_eye_state = EyeState.UNKNOWN

    def _classify_ear(self, average_ear: float) -> EyeState:
        if average_ear <= self.ear_closed_threshold:
            return EyeState.CLOSED
        if average_ear >= self.ear_open_threshold:
            return EyeState.OPEN
        if self._last_eye_state in (EyeState.OPEN, EyeState.CLOSED):
            return self._last_eye_state
        return EyeState.UNKNOWN

    def _unknown_result(self) -> EyeTrackingResult:
        self._last_eye_state = EyeState.UNKNOWN
        return EyeTrackingResult(
            left_ear=None,
            right_ear=None,
            average_ear=None,
            eye_state=EyeState.UNKNOWN,
        )
