import math
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from detection.face_detection import LandmarkPoint
from detection.head_pose import (
    HeadDirection,
    HeadPoseEstimator,
    MODEL_3D_POINTS,
)
from detection.landmark_indices import HEAD_POSE_LANDMARK_INDICES


def _project_synthetic_landmarks(
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float,
    width: int = 1280,
    height: int = 720,
) -> list[LandmarkPoint]:
    camera_matrix = np.array(
        [[float(width), 0.0, width / 2.0], [0.0, float(width), height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    rvec = np.deg2rad([pitch_deg, yaw_deg, roll_deg]).reshape(3, 1)
    tvec = np.array([[0.0], [0.0], [2000.0]], dtype=np.float64)
    pts_2d, _ = cv2.projectPoints(MODEL_3D_POINTS, rvec, tvec, camera_matrix, dist_coeffs)
    pts_2d = pts_2d.reshape(-1, 2)

    landmarks = [LandmarkPoint(0.5, 0.5, 0.0) for _ in range(478)]
    for idx, (px, py) in zip(HEAD_POSE_LANDMARK_INDICES, pts_2d):
        landmarks[idx] = LandmarkPoint(float(px / width), float(py / height), 0.0)
    return landmarks


class HeadPoseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.estimator = HeadPoseEstimator(
            yaw_threshold=25.0,
            pitch_threshold=20.0,
            roll_threshold=30.0,
        )

    def test_neutral_pose(self) -> None:
        result = self.estimator.estimate_pose(
            _project_synthetic_landmarks(0.0, 0.0, 0.0), 1280, 720
        )
        self.assertTrue(result.is_valid)
        self.assertEqual(result.direction, HeadDirection.FORWARD)
        assert result.yaw is not None and result.pitch is not None and result.roll is not None
        self.assertAlmostEqual(result.yaw, 0.0, delta=0.5)
        self.assertAlmostEqual(result.pitch, 0.0, delta=0.5)
        self.assertAlmostEqual(result.roll, 0.0, delta=0.5)

    def test_left_right_up_down_and_tilt(self) -> None:
        cases = [
            ((0.0, -35.0, 0.0), HeadDirection.LOOKING_LEFT),
            ((0.0, 35.0, 0.0), HeadDirection.LOOKING_RIGHT),
            ((-30.0, 0.0, 0.0), HeadDirection.LOOKING_UP),
            ((30.0, 0.0, 0.0), HeadDirection.LOOKING_DOWN),
            ((0.0, 0.0, 40.0), HeadDirection.HEAD_TILT),
        ]
        for (pitch, yaw, roll), expected in cases:
            with self.subTest(expected=expected):
                result = self.estimator.estimate_pose(
                    _project_synthetic_landmarks(pitch, yaw, roll), 1280, 720
                )
                self.assertTrue(result.is_valid)
                self.assertEqual(result.direction, expected)

    def test_calibration_and_reset(self) -> None:
        self.estimator.calibrate_neutral_pose(10.0, -5.0, 3.0)
        result = self.estimator.estimate_pose(
            _project_synthetic_landmarks(-5.0, 10.0, 3.0), 1280, 720
        )
        self.assertTrue(result.is_valid)
        self.assertEqual(result.direction, HeadDirection.FORWARD)

        self.estimator.reset()
        self.assertEqual(
            self.estimator.classify_direction(None, 0.0, 0.0),
            HeadDirection.UNKNOWN,
        )

    def test_invalid_landmarks_and_failed_solvepnp(self) -> None:
        missing = self.estimator.estimate_pose(None, 1280, 720)
        self.assertFalse(missing.is_valid)
        self.assertEqual(missing.direction, HeadDirection.UNKNOWN)

        short = self.estimator.estimate_pose([LandmarkPoint(0.5, 0.5, 0.0)] * 5, 1280, 720)
        self.assertFalse(short.is_valid)
        self.assertEqual(short.direction, HeadDirection.UNKNOWN)

        bad_landmarks = _project_synthetic_landmarks(0.0, 0.0, 0.0)
        bad_landmarks[HEAD_POSE_LANDMARK_INDICES[0]] = LandmarkPoint(math.nan, 0.5, 0.0)
        nan_result = self.estimator.estimate_pose(bad_landmarks, 1280, 720)
        self.assertFalse(nan_result.is_valid)
        self.assertEqual(nan_result.direction, HeadDirection.UNKNOWN)

        with patch.object(cv2, "solvePnP", return_value=(False, None, None)):
            failed = self.estimator.estimate_pose(
                _project_synthetic_landmarks(0.0, 0.0, 0.0), 1280, 720
            )
            self.assertFalse(failed.is_valid)
            self.assertEqual(failed.direction, HeadDirection.UNKNOWN)


if __name__ == "__main__":
    unittest.main()
