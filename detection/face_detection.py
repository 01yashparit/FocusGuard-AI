"""Real-time face detection and facial landmark extraction via MediaPipe."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from config import (
    MEDIAPIPE_MODEL_PATH,
    MIN_FACE_DETECTION_CONFIDENCE,
    MIN_FACE_PRESENCE_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    NUM_FACES,
)
from detection.landmark_indices import (
    FACE_OUTLINE_LOOP,
    FACIAL_REGION_INDICES,
    LEFT_EYE_EAR_INDICES,
    RIGHT_EYE_EAR_INDICES,
)


class DetectionStatus(str, Enum):
    """Explicit face-detection states displayed in the preview."""

    INITIALIZING_MODEL = "INITIALIZING MODEL"
    FACE_DETECTED = "FACE DETECTED"
    NO_FACE_DETECTED = "NO FACE DETECTED"
    MODEL_ERROR = "MODEL ERROR"


class FaceDetectionError(RuntimeError):
    """Base exception for face-detection setup and inference failures."""


class FaceDetectionModelError(FaceDetectionError):
    """Raised when the MediaPipe Face Landmarker model cannot be loaded."""


@dataclass(frozen=True)
class LandmarkPoint:
    """Normalized 3D facial landmark coordinate from MediaPipe."""

    x: float
    y: float
    z: float


@dataclass(frozen=True)
class FaceDetectionResult:
    """Structured per-frame output from FaceDetection."""

    status: DetectionStatus
    face_detected: bool
    landmarks: tuple[LandmarkPoint, ...]
    timestamp_ms: int
    error_message: str | None = None


# Landmark indices and outlines are defined in detection.landmark_indices.


def normalized_to_pixel(
    x: float,
    y: float,
    image_width: int,
    image_height: int,
) -> tuple[int, int] | None:
    """Convert normalized [0, 1] coordinates to clamped pixel (x, y) or None."""
    if image_width <= 0 or image_height <= 0:
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        return None

    px = min(int(round(x * (image_width - 1))), image_width - 1)
    py = min(int(round(y * (image_height - 1))), image_height - 1)
    return (px, py)


def get_region_landmarks(
    landmarks: Sequence[LandmarkPoint],
    region_name: str,
) -> tuple[LandmarkPoint, ...]:
    """Return landmarks belonging to a named region in FACIAL_REGION_INDICES."""
    indices = FACIAL_REGION_INDICES.get(region_name)
    if indices is None:
        raise KeyError(f"Unknown facial region: {region_name}")
    if not landmarks:
        return ()
    total = len(landmarks)
    return tuple(landmarks[idx] for idx in indices if 0 <= idx < total)


class FaceDetection:
    """Detect a face and extract 3D facial landmarks using MediaPipe Tasks."""

    def __init__(
        self,
        model_path: str = MEDIAPIPE_MODEL_PATH,
        num_faces: int = NUM_FACES,
        min_face_detection_confidence: float = MIN_FACE_DETECTION_CONFIDENCE,
        min_face_presence_confidence: float = MIN_FACE_PRESENCE_CONFIDENCE,
        min_tracking_confidence: float = MIN_TRACKING_CONFIDENCE,
        landmarker_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not model_path.strip():
            raise ValueError("model_path must not be empty")
        if num_faces <= 0:
            raise ValueError("num_faces must be greater than zero")

        self.model_path = model_path
        self.num_faces = num_faces
        self.min_face_detection_confidence = min_face_detection_confidence
        self.min_face_presence_confidence = min_face_presence_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self._landmarker_factory = landmarker_factory

        self._landmarker: Any = None
        self._mp_module: Any = None
        self._status = DetectionStatus.INITIALIZING_MODEL
        self._landmarks: tuple[LandmarkPoint, ...] = ()
        self._face_detected = False
        self._last_timestamp_ms = -1

    @property
    def status(self) -> DetectionStatus:
        """Current model/detection status."""
        return self._status

    def initialize(self) -> None:
        """Load the MediaPipe Face Landmarker model once for VIDEO mode."""
        if self._landmarker is not None:
            return

        self._status = DetectionStatus.INITIALIZING_MODEL
        model_file = Path(self.model_path)
        if not model_file.is_file():
            self._status = DetectionStatus.MODEL_ERROR
            raise FaceDetectionModelError(
                f"MediaPipe model file not found at '{self.model_path}'. "
                "Download face_landmarker.task and place it at the configured path."
            )

        try:
            if self._landmarker_factory is not None:
                self._landmarker = self._landmarker_factory(self)
            else:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision

                base_options = mp_python.BaseOptions(
                    model_asset_path=str(model_file)
                )
                options = vision.FaceLandmarkerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.VIDEO,
                    num_faces=self.num_faces,
                    min_face_detection_confidence=self.min_face_detection_confidence,
                    min_face_presence_confidence=self.min_face_presence_confidence,
                    min_tracking_confidence=self.min_tracking_confidence,
                )
                self._mp_module = mp
                self._landmarker = vision.FaceLandmarker.create_from_options(options)
        except FaceDetectionModelError:
            self._status = DetectionStatus.MODEL_ERROR
            raise
        except Exception as exc:
            self._status = DetectionStatus.MODEL_ERROR
            raise FaceDetectionModelError(
                f"Unable to initialize MediaPipe Face Landmarker: {exc}"
            ) from exc

        self._status = DetectionStatus.NO_FACE_DETECTED

    def detect_face(
        self,
        frame: np.ndarray,
        timestamp_ms: int | None = None,
    ) -> FaceDetectionResult:
        """Run Face Landmarker on a BGR frame and return structured results."""
        if self._landmarker is None:
            self._clear_detection(DetectionStatus.MODEL_ERROR)
            return FaceDetectionResult(
                status=DetectionStatus.MODEL_ERROR,
                face_detected=False,
                landmarks=(),
                timestamp_ms=0,
                error_message="FaceDetection is not initialized.",
            )

        if not self._is_valid_bgr_frame(frame):
            self._clear_detection(DetectionStatus.NO_FACE_DETECTED)
            return FaceDetectionResult(
                status=DetectionStatus.NO_FACE_DETECTED,
                face_detected=False,
                landmarks=(),
                timestamp_ms=max(0, self._last_timestamp_ms),
                error_message="Invalid BGR frame.",
            )

        ts_ms = self._next_timestamp_ms(timestamp_ms)

        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = self._create_mp_image(rgb_frame)
            raw_result = self._landmarker.detect_for_video(mp_image, ts_ms)
        except Exception as exc:
            self._clear_detection(DetectionStatus.MODEL_ERROR)
            return FaceDetectionResult(
                status=DetectionStatus.MODEL_ERROR,
                face_detected=False,
                landmarks=(),
                timestamp_ms=ts_ms,
                error_message=f"Face detection inference failed: {exc}",
            )

        face_landmarks_list = getattr(raw_result, "face_landmarks", None) or []
        if not face_landmarks_list:
            self._clear_detection(DetectionStatus.NO_FACE_DETECTED)
            return FaceDetectionResult(
                status=DetectionStatus.NO_FACE_DETECTED,
                face_detected=False,
                landmarks=(),
                timestamp_ms=ts_ms,
            )

        extracted = tuple(
            LandmarkPoint(float(lm.x), float(lm.y), float(lm.z))
            for lm in face_landmarks_list[0]
        )
        self._landmarks = extracted
        self._face_detected = True
        self._status = DetectionStatus.FACE_DETECTED
        return FaceDetectionResult(
            status=DetectionStatus.FACE_DETECTED,
            face_detected=True,
            landmarks=extracted,
            timestamp_ms=ts_ms,
        )

    def get_landmarks(self) -> tuple[LandmarkPoint, ...]:
        """Return the latest detected landmarks, or empty tuple when absent."""
        return self._landmarks

    def is_face_detected(self) -> bool:
        """Return whether a face was detected in the most recent frame."""
        return self._face_detected

    def close(self) -> None:
        """Release MediaPipe Face Landmarker resources safely."""
        landmarker, self._landmarker = self._landmarker, None
        self._clear_detection(DetectionStatus.INITIALIZING_MODEL)
        if landmarker is not None:
            close_fn = getattr(landmarker, "close", None)
            if callable(close_fn):
                close_fn()

    def _clear_detection(self, status: DetectionStatus) -> None:
        self._landmarks = ()
        self._face_detected = False
        self._status = status

    def _next_timestamp_ms(self, timestamp_ms: int | None) -> int:
        if timestamp_ms is None:
            candidate = time.monotonic_ns() // 1_000_000
        else:
            candidate = int(timestamp_ms)
        if candidate <= self._last_timestamp_ms:
            candidate = self._last_timestamp_ms + 1
        self._last_timestamp_ms = candidate
        return candidate

    def _create_mp_image(self, rgb_frame: np.ndarray) -> Any:
        if self._mp_module is None:
            return rgb_frame
        return self._mp_module.Image(
            image_format=self._mp_module.ImageFormat.SRGB,
            data=rgb_frame,
        )

    @staticmethod
    def _is_valid_bgr_frame(frame: object) -> bool:
        return (
            isinstance(frame, np.ndarray)
            and frame.ndim == 3
            and frame.shape[0] > 0
            and frame.shape[1] > 0
            and frame.shape[2] == 3
            and frame.size > 0
        )


def draw_face_landmarks(
    frame: np.ndarray,
    landmarks: Sequence[LandmarkPoint],
    *,
    show_face_landmarks: bool = True,
    show_eye_landmarks: bool = True,
    show_face_outline: bool = True,
) -> None:
    """Draw lightweight facial region overlays onto a BGR frame in-place."""
    if not landmarks:
        return

    height, width = frame.shape[:2]
    total = len(landmarks)

    def to_px(idx: int) -> tuple[int, int] | None:
        if not 0 <= idx < total:
            return None
        lm = landmarks[idx]
        return normalized_to_pixel(lm.x, lm.y, width, height)

    if show_face_outline:
        outline_points = [
            pt for idx in FACE_OUTLINE_LOOP if (pt := to_px(idx)) is not None
        ]
        if len(outline_points) >= 2:
            cv2.polylines(
                frame,
                [np.array(outline_points, dtype=np.int32)],
                isClosed=True,
                color=(85, 183, 168),
                thickness=1,
                lineType=cv2.LINE_AA,
            )

    if show_face_landmarks:
        for region_name, color in (
            ("left_eyebrow", (105, 167, 232)),
            ("right_eyebrow", (105, 167, 232)),
            ("nose", (230, 182, 92)),
            ("mouth", (228, 109, 114)),
        ):
            for idx in FACIAL_REGION_INDICES[region_name]:
                pt = to_px(idx)
                if pt is not None:
                    cv2.circle(frame, pt, 1, color, -1, cv2.LINE_AA)

    if show_eye_landmarks:
        for region_name in ("left_eye", "right_eye"):
            for idx in FACIAL_REGION_INDICES[region_name]:
                pt = to_px(idx)
                if pt is not None:
                    cv2.circle(frame, pt, 2, (133, 214, 195), -1, cv2.LINE_AA)
