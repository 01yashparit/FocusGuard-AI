"""Real-time head-pose estimation using OpenCV solvePnP and MediaPipe landmarks."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import math

import cv2
import numpy as np

from config import PITCH_THRESHOLD, ROLL_THRESHOLD, YAW_THRESHOLD
from detection.face_detection import LandmarkPoint
from detection.landmark_indices import HEAD_POSE_LANDMARK_INDICES

# Generic 3D facial reference model in millimetres aligned with OpenCV camera
# coordinates (+X right, +Y down, +Z away from camera). Ordering matches
# HEAD_POSE_LANDMARK_INDICES: (nose tip, chin, left eye outer, right eye outer,
# left mouth corner, right mouth corner).
MODEL_3D_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),          # 1: nose tip
        (0.0, 330.0, 65.0),       # 152: chin
        (225.0, -170.0, 135.0),   # 263: left eye outer corner
        (-225.0, -170.0, 135.0),  # 33: right eye outer corner
        (150.0, 150.0, 125.0),    # 291: left mouth corner
        (-150.0, 150.0, 125.0),   # 61: right mouth corner
    ],
    dtype=np.float64,
)


class HeadDirection(str, Enum):
    """Classified observable head orientation."""

    FORWARD = "FORWARD"
    LOOKING_LEFT = "LOOKING_LEFT"
    LOOKING_RIGHT = "LOOKING_RIGHT"
    LOOKING_UP = "LOOKING_UP"
    LOOKING_DOWN = "LOOKING_DOWN"
    HEAD_TILT = "HEAD_TILT"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class HeadPoseResult:
    """Per-frame output from HeadPoseEstimator."""

    yaw: float | None
    pitch: float | None
    roll: float | None
    direction: HeadDirection
    rvec: np.ndarray | None
    tvec: np.ndarray | None
    is_valid: bool
    error_message: str | None = None


class HeadPoseEstimator:
    """Estimate head yaw, pitch, roll, and direction via cv2.solvePnP."""

    def __init__(
        self,
        yaw_threshold: float = YAW_THRESHOLD,
        pitch_threshold: float = PITCH_THRESHOLD,
        roll_threshold: float = ROLL_THRESHOLD,
    ) -> None:
        if yaw_threshold <= 0.0:
            raise ValueError("yaw_threshold must be greater than zero")
        if pitch_threshold <= 0.0:
            raise ValueError("pitch_threshold must be greater than zero")
        if roll_threshold <= 0.0:
            raise ValueError("roll_threshold must be greater than zero")

        self.yaw_threshold = yaw_threshold
        self.pitch_threshold = pitch_threshold
        self.roll_threshold = roll_threshold

        self._yaw_offset = 0.0
        self._pitch_offset = 0.0
        self._roll_offset = 0.0

    def estimate_pose(
        self,
        landmarks: Sequence[LandmarkPoint] | None,
        image_width: int,
        image_height: int,
    ) -> HeadPoseResult:
        """Estimate head pose from MediaPipe landmarks and frame dimensions."""
        if image_width <= 0 or image_height <= 0:
            return self._unknown_result("Invalid image dimensions.")
        if not landmarks:
            return self._unknown_result("Missing facial landmarks.")

        max_required_idx = max(HEAD_POSE_LANDMARK_INDICES)
        if len(landmarks) <= max_required_idx:
            return self._unknown_result("Insufficient facial landmarks.")

        image_points_list: list[tuple[float, float]] = []
        for idx in HEAD_POSE_LANDMARK_INDICES:
            lm = landmarks[idx]
            if lm is None:
                return self._unknown_result(f"Missing landmark index {idx}.")
            x = float(lm.x)
            y = float(lm.y)
            if not (math.isfinite(x) and math.isfinite(y)):
                return self._unknown_result(f"Non-finite landmark index {idx}.")
            image_points_list.append((x * float(image_width), y * float(image_height)))

        image_points = np.asarray(image_points_list, dtype=np.float64)
        focal_length = float(image_width)
        center = (float(image_width) / 2.0, float(image_height) / 2.0)
        camera_matrix = np.array(
            [
                [focal_length, 0.0, center[0]],
                [0.0, focal_length, center[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        try:
            success, rvec, tvec = cv2.solvePnP(
                MODEL_3D_POINTS,
                image_points,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        except cv2.error as exc:
            return self._unknown_result(f"solvePnP error: {exc}")

        if not success or rvec is None or tvec is None:
            return self._unknown_result("solvePnP failed to converge.")
        if not (np.all(np.isfinite(rvec)) and np.all(np.isfinite(tvec))):
            return self._unknown_result("solvePnP returned non-finite pose.")

        angles = self.calculate_angles(rvec)
        if angles is None:
            return self._unknown_result("Unable to decompose rotation matrix.")

        raw_yaw, raw_pitch, raw_roll = angles
        yaw = raw_yaw - self._yaw_offset
        pitch = raw_pitch - self._pitch_offset
        roll = raw_roll - self._roll_offset
        direction = self.classify_direction(yaw, pitch, roll)

        return HeadPoseResult(
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            direction=direction,
            rvec=rvec,
            tvec=tvec,
            is_valid=True,
        )

    def calculate_angles(
        self, rvec: np.ndarray
    ) -> tuple[float, float, float] | None:
        """Convert a Rodrigues rotation vector into (yaw, pitch, roll) degrees."""
        if rvec is None or not np.all(np.isfinite(rvec)):
            return None
        try:
            rotation_matrix, _ = cv2.Rodrigues(rvec)
            angles, *_ = cv2.RQDecomp3x3(rotation_matrix)
        except cv2.error:
            return None

        pitch = float(angles[0])
        yaw = float(angles[1])
        roll = float(angles[2])
        if not (math.isfinite(yaw) and math.isfinite(pitch) and math.isfinite(roll)):
            return None
        return (yaw, pitch, roll)

    def classify_direction(
        self,
        yaw: float | None,
        pitch: float | None,
        roll: float | None,
    ) -> HeadDirection:
        """Classify head direction relative to configured angle thresholds."""
        if yaw is None or pitch is None or roll is None:
            return HeadDirection.UNKNOWN
        if not (math.isfinite(yaw) and math.isfinite(pitch) and math.isfinite(roll)):
            return HeadDirection.UNKNOWN

        yaw_ratio = abs(yaw) / self.yaw_threshold
        pitch_ratio = abs(pitch) / self.pitch_threshold
        roll_ratio = abs(roll) / self.roll_threshold

        max_ratio = max(yaw_ratio, pitch_ratio, roll_ratio)
        if max_ratio <= 1.0:
            return HeadDirection.FORWARD

        if yaw_ratio == max_ratio:
            return HeadDirection.LOOKING_RIGHT if yaw > 0 else HeadDirection.LOOKING_LEFT
        if pitch_ratio == max_ratio:
            return HeadDirection.LOOKING_DOWN if pitch > 0 else HeadDirection.LOOKING_UP
        return HeadDirection.HEAD_TILT

    def calibrate_neutral_pose(
        self, yaw: float, pitch: float, roll: float
    ) -> None:
        """Store neutral head-angle offsets from a calibrated forward pose."""
        if not (math.isfinite(yaw) and math.isfinite(pitch) and math.isfinite(roll)):
            raise ValueError("Calibration angles must be finite numbers")
        self._yaw_offset = float(yaw)
        self._pitch_offset = float(pitch)
        self._roll_offset = float(roll)

    def reset(self) -> None:
        """Clear stored neutral-pose calibration offsets."""
        self._yaw_offset = 0.0
        self._pitch_offset = 0.0
        self._roll_offset = 0.0

    @staticmethod
    def _unknown_result(error_message: str) -> HeadPoseResult:
        return HeadPoseResult(
            yaw=None,
            pitch=None,
            roll=None,
            direction=HeadDirection.UNKNOWN,
            rvec=None,
            tvec=None,
            is_valid=False,
            error_message=error_message,
        )
