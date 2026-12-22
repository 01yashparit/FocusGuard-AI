"""Application configuration for FocusGuard AI."""

from dataclasses import dataclass

MEDIAPIPE_MODEL_PATH = "models/face_landmarker.task"

NUM_FACES = 1

MIN_FACE_DETECTION_CONFIDENCE = 0.5
MIN_FACE_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

SHOW_FACE_LANDMARKS = True
SHOW_EYE_LANDMARKS = True
SHOW_FACE_OUTLINE = True

# Phase 3: Eye tracking, EAR, and blink detection settings (initial defaults).
EAR_CLOSED_THRESHOLD = 0.20
EAR_OPEN_THRESHOLD = 0.25

MIN_BLINK_DURATION = 0.08
MAX_BLINK_DURATION = 0.50

SHOW_EAR_VALUES = True
SHOW_EYE_STATUS = True

# Phase 4: Drowsiness estimation settings (initial defaults; calibrate per user).
DROWSINESS_CLOSURE_THRESHOLD = 2.0
DROWSINESS_ANALYSIS_WINDOW = 60.0
REPEATED_CLOSURE_THRESHOLD = 2
RECOVERY_CONFIRMATION_DURATION = 0.5

SHOW_DROWSINESS_STATUS = True
SHOW_CLOSURE_DURATION = True
SHOW_BLINK_STATISTICS = True

# Phase 5: Head-pose estimation and distraction settings (initial defaults).
YAW_THRESHOLD = 25.0
PITCH_THRESHOLD = 20.0
ROLL_THRESHOLD = 30.0

DISTRACTION_DURATION_THRESHOLD = 5.0
DISTRACTION_RECOVERY_DURATION = 1.0

SHOW_HEAD_POSE = True
SHOW_HEAD_DIRECTION = True
SHOW_DISTRACTION_STATUS = True

# Phase 6: YOLO mobile phone detection settings (initial defaults).
YOLO_MODEL_PATH = "models/phone_detector.pt"

PHONE_CLASS_NAME = "cell phone"
PHONE_CONFIDENCE_THRESHOLD = 0.55

PHONE_INFERENCE_INTERVAL = 3
PHONE_HISTORY_WINDOW = 2.0
PHONE_CONFIRMATION_RATIO = 0.6

SHOW_PHONE_DETECTION = True
SHOW_PHONE_CONFIDENCE = True

# Phase 7: Behaviour engine, temporal validation, and alert settings.
ALERT_COOLDOWN = 10.0
VOICE_ALERTS_ENABLED = True

STATE_CONFIRMATION_DURATION = 1.0
STATE_RECOVERY_DURATION = 1.0

SHOW_BEHAVIOUR_STATUS = True
SHOW_VISUAL_ALERTS = True

# Phase 8: Database, session analytics, and desktop dashboard settings.
DATABASE_PATH = "database/focusguard.db"
EXPORTS_DIR = "exports"


@dataclass(frozen=True)
class AppConfig:
    """Settings for camera capture, detection modules, and preview window."""

    camera_index: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    target_display_fps: int = 30
    window_title: str = "FocusGuard AI - Live Camera Preview"
    horizontal_flip: bool = True

    mediapipe_model_path: str = MEDIAPIPE_MODEL_PATH
    num_faces: int = NUM_FACES
    min_face_detection_confidence: float = MIN_FACE_DETECTION_CONFIDENCE
    min_face_presence_confidence: float = MIN_FACE_PRESENCE_CONFIDENCE
    min_tracking_confidence: float = MIN_TRACKING_CONFIDENCE

    show_face_landmarks: bool = SHOW_FACE_LANDMARKS
    show_eye_landmarks: bool = SHOW_EYE_LANDMARKS
    show_face_outline: bool = SHOW_FACE_OUTLINE

    ear_closed_threshold: float = EAR_CLOSED_THRESHOLD
    ear_open_threshold: float = EAR_OPEN_THRESHOLD
    min_blink_duration: float = MIN_BLINK_DURATION
    max_blink_duration: float = MAX_BLINK_DURATION
    show_ear_values: bool = SHOW_EAR_VALUES
    show_eye_status: bool = SHOW_EYE_STATUS

    drowsiness_closure_threshold: float = DROWSINESS_CLOSURE_THRESHOLD
    drowsiness_analysis_window: float = DROWSINESS_ANALYSIS_WINDOW
    repeated_closure_threshold: int = REPEATED_CLOSURE_THRESHOLD
    recovery_confirmation_duration: float = RECOVERY_CONFIRMATION_DURATION
    show_drowsiness_status: bool = SHOW_DROWSINESS_STATUS
    show_closure_duration: bool = SHOW_CLOSURE_DURATION
    show_blink_statistics: bool = SHOW_BLINK_STATISTICS

    yaw_threshold: float = YAW_THRESHOLD
    pitch_threshold: float = PITCH_THRESHOLD
    roll_threshold: float = ROLL_THRESHOLD
    distraction_duration_threshold: float = DISTRACTION_DURATION_THRESHOLD
    distraction_recovery_duration: float = DISTRACTION_RECOVERY_DURATION
    show_head_pose: bool = SHOW_HEAD_POSE
    show_head_direction: bool = SHOW_HEAD_DIRECTION
    show_distraction_status: bool = SHOW_DISTRACTION_STATUS

    yolo_model_path: str = YOLO_MODEL_PATH
    phone_class_name: str = PHONE_CLASS_NAME
    phone_confidence_threshold: float = PHONE_CONFIDENCE_THRESHOLD
    phone_inference_interval: int = PHONE_INFERENCE_INTERVAL
    phone_history_window: float = PHONE_HISTORY_WINDOW
    phone_confirmation_ratio: float = PHONE_CONFIRMATION_RATIO
    show_phone_detection: bool = SHOW_PHONE_DETECTION
    show_phone_confidence: bool = SHOW_PHONE_CONFIDENCE

    alert_cooldown: float = ALERT_COOLDOWN
    voice_alerts_enabled: bool = VOICE_ALERTS_ENABLED
    state_confirmation_duration: float = STATE_CONFIRMATION_DURATION
    state_recovery_duration: float = STATE_RECOVERY_DURATION
    show_behaviour_status: bool = SHOW_BEHAVIOUR_STATUS
    show_visual_alerts: bool = SHOW_VISUAL_ALERTS

    database_path: str = DATABASE_PATH
    exports_dir: str = EXPORTS_DIR

    def __post_init__(self) -> None:
        if self.camera_index < 0:
            raise ValueError("camera_index must be zero or greater")
        if self.camera_width <= 0 or self.camera_height <= 0:
            raise ValueError("camera resolution must be greater than zero")
        if self.target_display_fps <= 0:
            raise ValueError("target_display_fps must be greater than zero")
        if not self.window_title.strip():
            raise ValueError("window_title must not be empty")
        if not self.mediapipe_model_path.strip():
            raise ValueError("mediapipe_model_path must not be empty")
        if self.num_faces <= 0:
            raise ValueError("num_faces must be greater than zero")
        for name, value in (
            ("min_face_detection_confidence", self.min_face_detection_confidence),
            ("min_face_presence_confidence", self.min_face_presence_confidence),
            ("min_tracking_confidence", self.min_tracking_confidence),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0")
        if self.ear_closed_threshold <= 0.0:
            raise ValueError("ear_closed_threshold must be greater than zero")
        if self.ear_open_threshold < self.ear_closed_threshold:
            raise ValueError(
                "ear_open_threshold must be greater than or equal to ear_closed_threshold"
            )
        if self.min_blink_duration <= 0.0:
            raise ValueError("min_blink_duration must be greater than zero")
        if self.max_blink_duration < self.min_blink_duration:
            raise ValueError(
                "max_blink_duration must be greater than or equal to min_blink_duration"
            )
        if self.drowsiness_closure_threshold <= 0.0:
            raise ValueError("drowsiness_closure_threshold must be greater than zero")
        if self.drowsiness_analysis_window <= 0.0:
            raise ValueError("drowsiness_analysis_window must be greater than zero")
        if self.repeated_closure_threshold < 1:
            raise ValueError("repeated_closure_threshold must be at least 1")
        if self.recovery_confirmation_duration < 0.0:
            raise ValueError("recovery_confirmation_duration must be non-negative")
        if self.yaw_threshold <= 0.0:
            raise ValueError("yaw_threshold must be greater than zero")
        if self.pitch_threshold <= 0.0:
            raise ValueError("pitch_threshold must be greater than zero")
        if self.roll_threshold <= 0.0:
            raise ValueError("roll_threshold must be greater than zero")
        if self.distraction_duration_threshold <= 0.0:
            raise ValueError("distraction_duration_threshold must be greater than zero")
        if self.distraction_recovery_duration < 0.0:
            raise ValueError("distraction_recovery_duration must be non-negative")
        if not self.yolo_model_path.strip():
            raise ValueError("yolo_model_path must not be empty")
        if not self.phone_class_name.strip():
            raise ValueError("phone_class_name must not be empty")
        if not 0.0 <= self.phone_confidence_threshold <= 1.0:
            raise ValueError("phone_confidence_threshold must be between 0.0 and 1.0")
        if self.phone_inference_interval < 1:
            raise ValueError("phone_inference_interval must be at least 1")
        if self.phone_history_window <= 0.0:
            raise ValueError("phone_history_window must be greater than zero")
        if not 0.0 < self.phone_confirmation_ratio <= 1.0:
            raise ValueError("phone_confirmation_ratio must be in (0.0, 1.0]")
        if self.alert_cooldown < 0.0:
            raise ValueError("alert_cooldown must be non-negative")
        if self.state_confirmation_duration < 0.0:
            raise ValueError("state_confirmation_duration must be non-negative")
        if self.state_recovery_duration < 0.0:
            raise ValueError("state_recovery_duration must be non-negative")
        if not self.database_path.strip():
            raise ValueError("database_path must not be empty")
        if not self.exports_dir.strip():
            raise ValueError("exports_dir must not be empty")
