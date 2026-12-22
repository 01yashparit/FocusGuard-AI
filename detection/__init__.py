"""Detection modules for FocusGuard AI."""

from detection.blink_detection import BlinkDetectionResult, BlinkDetector
from detection.distraction_detection import (
    DistractionDetector,
    DistractionResult,
    DistractionState,
)
from detection.drowsiness_detection import (
    BlinkPatternAnalysis,
    DrowsinessDetector,
    DrowsinessResult,
    DrowsinessState,
    ProlongedClosureEvent,
)
from detection.eye_tracking import (
    EyeState,
    EyeTracker,
    EyeTrackingResult,
    calculate_ear,
)
from detection.face_detection import (
    DetectionStatus,
    FaceDetection,
    FaceDetectionError,
    FaceDetectionModelError,
    FaceDetectionResult,
    LandmarkPoint,
    draw_face_landmarks,
    get_region_landmarks,
    normalized_to_pixel,
)
from detection.head_pose import (
    HeadDirection,
    HeadPoseEstimator,
    HeadPoseResult,
    MODEL_3D_POINTS,
)
from detection.landmark_indices import (
    FACIAL_REGION_INDICES,
    HEAD_POSE_LANDMARK_INDICES,
    LEFT_EYE_EAR_INDICES,
    RIGHT_EYE_EAR_INDICES,
)
from detection.phone_detection import (
    PhoneBox,
    PhoneDetectionResult,
    PhoneDetector,
    PhoneDetectorError,
    PhoneDetectorModelError,
    draw_phone_detections,
)

__all__ = [
    "BlinkDetectionResult",
    "BlinkDetector",
    "BlinkPatternAnalysis",
    "DetectionStatus",
    "DistractionDetector",
    "DistractionResult",
    "DistractionState",
    "DrowsinessDetector",
    "DrowsinessResult",
    "DrowsinessState",
    "EyeState",
    "EyeTracker",
    "EyeTrackingResult",
    "FACIAL_REGION_INDICES",
    "FaceDetection",
    "FaceDetectionError",
    "FaceDetectionModelError",
    "FaceDetectionResult",
    "HEAD_POSE_LANDMARK_INDICES",
    "HeadDirection",
    "HeadPoseEstimator",
    "HeadPoseResult",
    "LEFT_EYE_EAR_INDICES",
    "LandmarkPoint",
    "MODEL_3D_POINTS",
    "PhoneBox",
    "PhoneDetectionResult",
    "PhoneDetector",
    "PhoneDetectorError",
    "PhoneDetectorModelError",
    "ProlongedClosureEvent",
    "RIGHT_EYE_EAR_INDICES",
    "calculate_ear",
    "draw_face_landmarks",
    "draw_phone_detections",
    "get_region_landmarks",
    "normalized_to_pixel",
]
