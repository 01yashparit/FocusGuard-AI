"""Background monitoring worker running Phase 1–7 pipeline off the UI thread."""

from dataclasses import dataclass
import time

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from config import AppConfig
from core.alert_manager import AlertManager
from core.behaviour_engine import BehaviourEngine, BehaviourState
from core.observation import build_observation
from core.phone_detection_tracker import (
    PhoneDetectionTracker,
    PhoneTrackingResult,
    PhoneTrackingState,
)
from database.session_repository import SessionRecord
from detection.blink_detection import BlinkDetector
from detection.distraction_detection import DistractionDetector
from detection.drowsiness_detection import DrowsinessDetector
from detection.eye_tracking import EyeTracker
from detection.face_detection import (
    DetectionStatus,
    FaceDetection,
    FaceDetectionError,
    draw_face_landmarks,
)
from detection.head_pose import HeadDirection, HeadPoseEstimator
from detection.phone_detection import (
    PhoneDetectionResult,
    PhoneDetector,
    PhoneDetectorError,
    draw_phone_detections,
)
from services.camera_service import CameraError, CameraService
from services.frame_processor import FrameProcessor, InvalidFrameError
from services.session_service import SessionService


@dataclass(frozen=True)
class MonitoringSnapshot:
    """Thread-safe snapshot emitted to the dashboard UI."""

    behaviour_state: str
    face_status: str
    eye_state: str
    ear_avg: float | None
    blink_count: int
    drowsiness_state: str
    head_direction: str
    distraction_state: str
    phone_state: str
    fps: float
    elapsed_seconds: float
    alert_message: str | None


class MonitoringWorker(QThread):
    """Run camera capture, AI detectors, behaviour engine, and alerts in a thread."""

    frame_ready = Signal(np.ndarray)
    metrics_ready = Signal(object)
    error_occurred = Signal(str)
    session_finished = Signal(object)

    def __init__(self, config: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self._stop_requested = False
        self._muted = not config.voice_alerts_enabled
        self._alert_manager: AlertManager | None = None

    def request_stop(self) -> None:
        """Signal the worker loop to exit cleanly."""
        self._stop_requested = True

    def set_muted(self, muted: bool) -> None:
        """Update voice-alert mute state safely."""
        self._muted = bool(muted)
        if self._alert_manager is not None:
            self._alert_manager.set_muted(self._muted)

    def run(self) -> None:
        cfg = self.config
        camera = CameraService(
            camera_index=cfg.camera_index,
            width=cfg.camera_width,
            height=cfg.camera_height,
        )
        processor = FrameProcessor(horizontal_flip=cfg.horizontal_flip)
        face_detector = FaceDetection(
            model_path=cfg.mediapipe_model_path,
            num_faces=cfg.num_faces,
            min_face_detection_confidence=cfg.min_face_detection_confidence,
            min_face_presence_confidence=cfg.min_face_presence_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
        eye_tracker = EyeTracker(
            ear_closed_threshold=cfg.ear_closed_threshold,
            ear_open_threshold=cfg.ear_open_threshold,
        )
        blink_detector = BlinkDetector(
            min_blink_duration=cfg.min_blink_duration,
            max_blink_duration=cfg.max_blink_duration,
        )
        drowsiness_detector = DrowsinessDetector(
            drowsiness_closure_threshold=cfg.drowsiness_closure_threshold,
            drowsiness_analysis_window=cfg.drowsiness_analysis_window,
            repeated_closure_threshold=cfg.repeated_closure_threshold,
            recovery_confirmation_duration=cfg.recovery_confirmation_duration,
            max_blink_duration=cfg.max_blink_duration,
        )
        head_pose_estimator = HeadPoseEstimator(
            yaw_threshold=cfg.yaw_threshold,
            pitch_threshold=cfg.pitch_threshold,
            roll_threshold=cfg.roll_threshold,
        )
        distraction_detector = DistractionDetector(
            distraction_duration_threshold=cfg.distraction_duration_threshold,
            distraction_recovery_duration=cfg.distraction_recovery_duration,
        )
        phone_detector = PhoneDetector(
            model_path=cfg.yolo_model_path,
            phone_class_name=cfg.phone_class_name,
            confidence_threshold=cfg.phone_confidence_threshold,
        )
        phone_tracker = PhoneDetectionTracker(
            history_window=cfg.phone_history_window,
            confirmation_ratio=cfg.phone_confirmation_ratio,
        )
        behaviour_engine = BehaviourEngine(
            confirmation_duration=cfg.state_confirmation_duration,
            recovery_duration=cfg.state_recovery_duration,
        )
        alert_manager = AlertManager(
            cooldown=cfg.alert_cooldown,
            voice_enabled=not self._muted,
        )
        self._alert_manager = alert_manager

        session_service = SessionService()
        phone_tracking = PhoneTrackingResult(
            state=PhoneTrackingState.UNKNOWN,
            confirmation_ratio=0.0,
            detection_duration=0.0,
            sample_count=0,
            reason="Initializing phone detector.",
        )
        last_phone_result = PhoneDetectionResult(
            phone_detected=False,
            detections=(),
            max_confidence=0.0,
            inference_time_ms=None,
            is_valid=False,
        )
        frame_index = 0
        record: SessionRecord | None = None

        try:
            camera.start()
            face_detector.initialize()
            phone_detector.load_model()
            session_service.start(time.monotonic())

            while not self._stop_requested:
                frame = processor.process(camera.read_frame())
                height, width = frame.shape[:2]
                detection = face_detector.detect_face(frame)
                if detection.face_detected:
                    eye_result = eye_tracker.update(detection.landmarks)
                    pose_result = head_pose_estimator.estimate_pose(
                        detection.landmarks, width, height
                    )
                    draw_face_landmarks(
                        frame,
                        detection.landmarks,
                        show_face_landmarks=cfg.show_face_landmarks,
                        show_eye_landmarks=cfg.show_eye_landmarks,
                        show_face_outline=cfg.show_face_outline,
                    )
                else:
                    eye_result = eye_tracker.update(None)
                    pose_result = head_pose_estimator.estimate_pose(None, width, height)

                now = time.monotonic()
                blink_result = blink_detector.update(eye_result.eye_state, timestamp=now)
                drowsiness_result = drowsiness_detector.update(
                    eye_result.eye_state,
                    ear=eye_result.average_ear,
                    blink_result=blink_result,
                    timestamp=now,
                )
                distraction_result = distraction_detector.update(
                    pose_result.direction if pose_result.is_valid else HeadDirection.UNKNOWN,
                    timestamp=now,
                )

                if frame_index % cfg.phone_inference_interval == 0:
                    last_phone_result = phone_detector.detect_phone(frame)
                    phone_tracking = phone_tracker.update(
                        last_phone_result.phone_detected
                        if last_phone_result.is_valid
                        else None,
                        timestamp=now,
                    )
                frame_index += 1

                if cfg.show_phone_detection and last_phone_result.detections:
                    draw_phone_detections(
                        frame,
                        last_phone_result.detections,
                        show_confidence=cfg.show_phone_confidence,
                    )

                observation = build_observation(
                    timestamp=now,
                    face_present=(
                        None
                        if detection.status == DetectionStatus.MODEL_ERROR
                        else detection.face_detected
                    ),
                    ear=eye_result.average_ear,
                    eye_state=eye_result.eye_state,
                    drowsiness_state=drowsiness_result.state,
                    head_direction=(
                        pose_result.direction
                        if pose_result.is_valid
                        else HeadDirection.UNKNOWN
                    ),
                    distraction_state=distraction_result.state,
                    phone_state=phone_tracking.state,
                    phone_confidence=(
                        last_phone_result.max_confidence
                        if last_phone_result.is_valid
                        else None
                    ),
                )
                behaviour_result = behaviour_engine.update(observation, timestamp=now)
                alert_event = alert_manager.trigger_alert(
                    behaviour_result.state, timestamp=now
                )
                session_service.record_state(
                    behaviour_result.state,
                    now,
                    blink_count=blink_result.blink_count,
                    alert_triggered=(alert_event is not None),
                )

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.frame_ready.emit(rgb_frame)
                self.metrics_ready.emit(
                    MonitoringSnapshot(
                        behaviour_state=behaviour_result.state.value,
                        face_status=detection.status.value,
                        eye_state=eye_result.eye_state.value,
                        ear_avg=eye_result.average_ear,
                        blink_count=blink_result.blink_count,
                        drowsiness_state=drowsiness_result.state.value,
                        head_direction=pose_result.direction.value,
                        distraction_state=distraction_result.state.value,
                        phone_state=phone_tracking.state.value,
                        fps=processor.fps,
                        elapsed_seconds=session_service.total_duration,
                        alert_message=(
                            alert_manager.current_alert.message
                            if alert_manager.current_alert is not None
                            and behaviour_result.state != BehaviourState.FOCUSED
                            else None
                        ),
                    )
                )
        except (
            CameraError,
            FaceDetectionError,
            PhoneDetectorError,
            InvalidFrameError,
            cv2.error,
        ) as exc:
            self.error_occurred.emit(str(exc))
        except Exception as exc:
            self.error_occurred.emit(f"Unexpected monitoring error: {exc}")
        finally:
            if session_service.is_active:
                record = session_service.stop(time.monotonic())
            try:
                phone_detector.close()
            except Exception:
                pass
            try:
                face_detector.close()
            except Exception:
                pass
            try:
                camera.stop()
            except Exception:
                pass
            if record is not None:
                self.session_finished.emit(record)
