import math
import unittest

from detection.eye_tracking import EyeState, EyeTracker, calculate_ear
from detection.face_detection import LandmarkPoint
from detection.landmark_indices import (
    LEFT_EYE_EAR_INDICES,
    RIGHT_EYE_EAR_INDICES,
)


def _make_eye_points(vertical_gap: float) -> list[LandmarkPoint]:
    """Build 6 synthetic eye landmarks with horizontal width 1.0."""
    half = vertical_gap / 2.0
    return [
        LandmarkPoint(0.0, 0.5, 0.0),         # P1
        LandmarkPoint(0.3, 0.5 - half, 0.0),  # P2
        LandmarkPoint(0.7, 0.5 - half, 0.0),  # P3
        LandmarkPoint(1.0, 0.5, 0.0),         # P4
        LandmarkPoint(0.7, 0.5 + half, 0.0),  # P5
        LandmarkPoint(0.3, 0.5 + half, 0.0),  # P6
    ]


def _make_face_landmarks(
    left_gap: float, right_gap: float
) -> list[LandmarkPoint]:
    landmarks = [LandmarkPoint(0.5, 0.5, 0.0) for _ in range(478)]
    for idx, pt in zip(LEFT_EYE_EAR_INDICES, _make_eye_points(left_gap)):
        landmarks[idx] = pt
    for idx, pt in zip(RIGHT_EYE_EAR_INDICES, _make_eye_points(right_gap)):
        landmarks[idx] = pt
    return landmarks


class EyeTrackingTests(unittest.TestCase):
    def test_calculate_ear_known_values(self) -> None:
        open_ear = calculate_ear(_make_eye_points(0.35))
        self.assertIsNotNone(open_ear)
        assert open_ear is not None
        self.assertAlmostEqual(open_ear, 0.35, places=6)

        closed_ear = calculate_ear(_make_eye_points(0.12))
        self.assertIsNotNone(closed_ear)
        assert closed_ear is not None
        self.assertAlmostEqual(closed_ear, 0.12, places=6)

    def test_calculate_ear_rejects_invalid_inputs(self) -> None:
        self.assertIsNone(calculate_ear(_make_eye_points(0.3)[:5]))

        zero_width = [
            LandmarkPoint(0.5, 0.5, 0.0),
            LandmarkPoint(0.5, 0.4, 0.0),
            LandmarkPoint(0.5, 0.4, 0.0),
            LandmarkPoint(0.5, 0.5, 0.0),
            LandmarkPoint(0.5, 0.6, 0.0),
            LandmarkPoint(0.5, 0.6, 0.0),
        ]
        self.assertIsNone(calculate_ear(zero_width))

        nan_points = _make_eye_points(0.3)
        nan_points[2] = LandmarkPoint(math.nan, 0.4, 0.0)
        self.assertIsNone(calculate_ear(nan_points))

    def test_eye_tracker_hysteresis_and_missing_landmarks(self) -> None:
        tracker = EyeTracker(ear_closed_threshold=0.20, ear_open_threshold=0.25)

        # Hysteresis band while UNKNOWN stays UNKNOWN.
        mid_result = tracker.update(_make_face_landmarks(0.22, 0.22))
        self.assertEqual(mid_result.eye_state, EyeState.UNKNOWN)

        # Open -> hysteresis band stays OPEN.
        open_result = tracker.update(_make_face_landmarks(0.32, 0.34))
        self.assertEqual(open_result.eye_state, EyeState.OPEN)
        assert open_result.average_ear is not None
        self.assertAlmostEqual(open_result.average_ear, 0.33, places=6)

        mid_after_open = tracker.update(_make_face_landmarks(0.22, 0.22))
        self.assertEqual(mid_after_open.eye_state, EyeState.OPEN)

        # Closed -> hysteresis band stays CLOSED.
        closed_result = tracker.update(_make_face_landmarks(0.15, 0.17))
        self.assertEqual(closed_result.eye_state, EyeState.CLOSED)

        mid_after_closed = tracker.update(_make_face_landmarks(0.22, 0.22))
        self.assertEqual(mid_after_closed.eye_state, EyeState.CLOSED)

        # Missing face resets state and clears EAR values.
        missing = tracker.update(None)
        self.assertEqual(missing.eye_state, EyeState.UNKNOWN)
        self.assertIsNone(missing.left_ear)
        self.assertIsNone(missing.right_ear)
        self.assertIsNone(missing.average_ear)

        # Insufficient landmark count returns UNKNOWN.
        short = tracker.update([LandmarkPoint(0.5, 0.5, 0.0)] * 10)
        self.assertEqual(short.eye_state, EyeState.UNKNOWN)

    def test_invalid_coordinate_in_one_eye_returns_unknown(self) -> None:
        tracker = EyeTracker()
        landmarks = _make_face_landmarks(0.30, 0.30)
        landmarks[LEFT_EYE_EAR_INDICES[1]] = LandmarkPoint(0.3, math.inf, 0.0)

        result = tracker.update(landmarks)
        self.assertIsNone(result.left_ear)
        self.assertIsNotNone(result.right_ear)
        self.assertIsNone(result.average_ear)
        self.assertEqual(result.eye_state, EyeState.UNKNOWN)


if __name__ == "__main__":
    unittest.main()
