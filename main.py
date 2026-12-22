"""Run FocusGuard AI with full Phase 1–7 monitoring and alert pipeline."""

import sys
import time

import cv2
import numpy as np

from config import AppConfig
from core.alert_manager import AlertEvent, AlertManager
from core.behaviour_engine import BehaviourEngine, BehaviourResult, BehaviourState
from core.observation import build_observation
from core.phone_detection_tracker import (
    PhoneDetectionTracker,
    PhoneTrackingResult,
    PhoneTrackingState,
)
from detection.blink_detection import BlinkDetectionResult, BlinkDetector
from detection.distraction_detection import (
    DistractionDetector,
    DistractionResult,
    DistractionState,
)
from detection.drowsiness_detection import (
    DrowsinessDetector,
    DrowsinessResult,
    DrowsinessState,
)
from detection.eye_tracking import EyeState, EyeTracker, EyeTrackingResult
from detection.face_detection import (
    DetectionStatus,
    FaceDetection,
    FaceDetectionError,
    draw_face_landmarks,
)
from detection.head_pose import HeadDirection, HeadPoseEstimator, HeadPoseResult
from detection.phone_detection import (
    PhoneDetectionResult,
    PhoneDetector,
    PhoneDetectorError,
    draw_phone_detections,
)
from services.camera_service import CameraError, CameraService
from services.frame_processor import FrameProcessor, InvalidFrameError

_STATUS_COLORS: dict[DetectionStatus, tuple[int, int, int]] = {
    DetectionStatus.FACE_DETECTED: (138, 185, 101),
    DetectionStatus.NO_FACE_DETECTED: (92, 182, 230),
    DetectionStatus.INITIALIZING_MODEL: (232, 167, 105),
    DetectionStatus.MODEL_ERROR: (114, 109, 228),
}

_EYE_COLORS: dict[EyeState, tuple[int, int, int]] = {
    EyeState.OPEN: (138, 185, 101),
    EyeState.CLOSED: (92, 182, 230),
    EyeState.UNKNOWN: (193, 178, 168),
}

_DROWSINESS_COLORS: dict[DrowsinessState, tuple[int, int, int]] = {
    DrowsinessState.NORMAL: (138, 185, 101),
    DrowsinessState.POSSIBLE_DROWSINESS: (92, 182, 230),
    DrowsinessState.UNKNOWN: (193, 178, 168),
}

_DISTRACTION_COLORS: dict[DistractionState, tuple[int, int, int]] = {
    DistractionState.NORMAL: (138, 185, 101),
    DistractionState.DISTRACTED: (92, 182, 230),
    DistractionState.UNKNOWN: (193, 178, 168),
}

_PHONE_COLORS: dict[PhoneTrackingState, tuple[int, int, int]] = {
    PhoneTrackingState.PHONE_DETECTED: (114, 109, 228),
    PhoneTrackingState.NOT_DETECTED: (138, 185, 101),
    PhoneTrackingState.UNKNOWN: (193, 178, 168),
}

_BEHAVIOUR_COLORS: dict[BehaviourState, tuple[int, int, int]] = {
    BehaviourState.FOCUSED: (168, 183, 85),
    BehaviourState.DISTRACTED: (92, 182, 230),
    BehaviourState.POSSIBLE_DROWSINESS: (92, 182, 230),
    BehaviourState.PHONE_DETECTED: (114, 109, 228),
    BehaviourState.AWAY: (114, 109, 228),
    BehaviourState.UNKNOWN: (193, 178, 168),
}


def _format_optional(value: float | None, precision: int = 2, suffix: str = "") -> str:
    return f"{value:.{precision}f}{suffix}" if value is not None else "--"


def _draw_overlay(
    frame: np.ndarray,
    fps: float,
    status: DetectionStatus,
    eye_result: EyeTrackingResult,
    blink_result: BlinkDetectionResult,
    drowsiness_result: DrowsinessResult,
    pose_result: HeadPoseResult,
    distraction_result: DistractionResult,
    phone_tracking: PhoneTrackingResult,
    behaviour_result: BehaviourResult,
    current_alert: AlertEvent | None,
    *,
    voice_muted: bool = False,
    show_ear_values: bool = True,
    show_eye_status: bool = True,
    show_drowsiness_status: bool = True,
    show_closure_duration: bool = True,
    show_blink_statistics: bool = True,
    show_head_pose: bool = True,
    show_head_direction: bool = True,
    show_distraction_status: bool = True,
    show_phone_detection: bool = True,
    show_behaviour_status: bool = True,
    show_visual_alerts: bool = True,
) -> None:
    voice_label = "MUTED" if voice_muted else "ON"
    lines: list[tuple[str, tuple[int, int, int], float, int]] = [
        (f"FocusGuard AI | Camera Active | Voice: {voice_label}", (242, 246, 250), 0.56, 2),
    ]
    if show_behaviour_status:
        lines.append(
            (
                f"State: {behaviour_result.state.value}",
                _BEHAVIOUR_COLORS.get(behaviour_result.state, (242, 246, 250)),
                0.60,
                2,
            )
        )
    lines.append(
        (
            f"Face: {status.value}",
            _STATUS_COLORS.get(status, (242, 246, 250)),
            0.50,
            1,
        )
    )
    if show_eye_status:
        lines.append(
            (
                f"Eyes: {eye_result.eye_state.value}",
                _EYE_COLORS.get(eye_result.eye_state, (242, 246, 250)),
                0.50,
                1,
            )
        )
    if show_closure_duration:
        lines.append(
            (
                f"Closure: {drowsiness_result.current_closure_duration:.2f}s",
                (232, 167, 105),
                0.50,
                1,
            )
        )
    if show_blink_statistics:
        lines.append(
            (
                f"Blinks: {blink_result.blink_count} | "
                f"Avg: {_format_optional(blink_result.average_blink_duration, 2, 's')}",
                (242, 246, 250),
                0.50,
                1,
            )
        )
    if show_ear_values:
        lines.append(
            (
                f"EAR L:{_format_optional(eye_result.left_ear)} "
                f"R:{_format_optional(eye_result.right_ear)} "
                f"Avg:{_format_optional(eye_result.average_ear)}",
                (242, 246, 250),
                0.50,
                1,
            )
        )
    if show_drowsiness_status:
        lines.append(
            (
                f"Drowsiness: {drowsiness_result.state.value}",
                _DROWSINESS_COLORS.get(drowsiness_result.state, (242, 246, 250)),
                0.50,
                1,
            )
        )
    if show_head_pose:
        lines.append(
            (
                f"Pose Y:{_format_optional(pose_result.yaw, 1)} "
                f"P:{_format_optional(pose_result.pitch, 1)} "
                f"R:{_format_optional(pose_result.roll, 1)}",
                (242, 246, 250),
                0.50,
                1,
            )
        )
    if show_head_direction:
        lines.append(
            (
                f"Head: {pose_result.direction.value} | "
                f"Away: {distraction_result.looking_away_duration:.2f}s",
                (232, 167, 105),
                0.50,
                1,
            )
        )
    if show_distraction_status:
        lines.append(
            (
                f"Distraction: {distraction_result.state.value}",
                _DISTRACTION_COLORS.get(distraction_result.state, (242, 246, 250)),
                0.50,
                1,
            )
        )
    if show_phone_detection:
        lines.append(
            (
                f"Phone: {phone_tracking.state.value} | "
                f"{phone_tracking.detection_duration:.2f}s",
                _PHONE_COLORS.get(phone_tracking.state, (242, 246, 250)),
                0.50,
                1,
            )
        )
    lines.append((f"FPS: {fps:.1f}", (133, 214, 195), 0.50, 1))

    box_bottom = 24 + len(lines) * 23
    cv2.rectangle(frame, (12, 12), (520, box_bottom), (24, 31, 42), thickness=-1)
    y = 36
    for text, color, scale, thickness in lines:
        cv2.putText(
            frame,
            text,
            (24, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
        y += 23

    if show_visual_alerts and current_alert is not None:
        height, width = frame.shape[:2]
        banner_top = max(0, height - 52)
        cv2.rectangle(
            frame,
            (12, banner_top),
            (max(12, width - 12), max(banner_top + 1, height - 12)),
            (42, 31, 72),
            thickness=-1,
        )
        cv2.putText(
            frame,
            f"ALERT: {current_alert.message}",
            (24, max(20, height - 26)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (242, 246, 250),
            2,
            cv2.LINE_AA,
        )


def run(config: AppConfig | None = None) -> int:
    """Start preview, run full Phase 1–7 pipeline, and always clean up."""
    app_config = config or AppConfig()
    camera = CameraService(
        camera_index=app_config.camera_index,
        width=app_config.camera_width,
        height=app_config.camera_height,
    )
    processor = FrameProcessor(horizontal_flip=app_config.horizontal_flip)
    face_detector = FaceDetection(
        model_path=app_config.mediapipe_model_path,
        num_faces=app_config.num_faces,
        min_face_detection_confidence=app_config.min_face_detection_confidence,
        min_face_presence_confidence=app_config.min_face_presence_confidence,
        min_tracking_confidence=app_config.min_tracking_confidence,
    )
    eye_tracker = EyeTracker(
        ear_closed_threshold=app_config.ear_closed_threshold,
        ear_open_threshold=app_config.ear_open_threshold,
    )
    blink_detector = BlinkDetector(
        min_blink_duration=app_config.min_blink_duration,
        max_blink_duration=app_config.max_blink_duration,
    )
    drowsiness_detector = DrowsinessDetector(
        drowsiness_closure_threshold=app_config.drowsiness_closure_threshold,
        drowsiness_analysis_window=app_config.drowsiness_analysis_window,
        repeated_closure_threshold=app_config.repeated_closure_threshold,
        recovery_confirmation_duration=app_config.recovery_confirmation_duration,
        max_blink_duration=app_config.max_blink_duration,
    )
    head_pose_estimator = HeadPoseEstimator(
        yaw_threshold=app_config.yaw_threshold,
        pitch_threshold=app_config.pitch_threshold,
        roll_threshold=app_config.roll_threshold,
    )
    distraction_detector = DistractionDetector(
        distraction_duration_threshold=app_config.distraction_duration_threshold,
        distraction_recovery_duration=app_config.distraction_recovery_duration,
    )
    phone_detector = PhoneDetector(
        model_path=app_config.yolo_model_path,
        phone_class_name=app_config.phone_class_name,
        confidence_threshold=app_config.phone_confidence_threshold,
    )
    phone_tracker = PhoneDetectionTracker(
        history_window=app_config.phone_history_window,
        confirmation_ratio=app_config.phone_confirmation_ratio,
    )
    behaviour_engine = BehaviourEngine(
        confirmation_duration=app_config.state_confirmation_duration,
        recovery_duration=app_config.state_recovery_duration,
    )
    alert_manager = AlertManager(
        cooldown=app_config.alert_cooldown,
        voice_enabled=app_config.voice_alerts_enabled,
    )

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
    exit_code = 0

    try:
        camera.start()
        face_detector.initialize()
        phone_detector.load_model()
        cv2.namedWindow(app_config.window_title, cv2.WINDOW_NORMAL)
        wait_delay_ms = max(1, round(1000 / app_config.target_display_fps))

        while True:
            loop_started_at = time.perf_counter()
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
                    show_face_landmarks=app_config.show_face_landmarks,
                    show_eye_landmarks=app_config.show_eye_landmarks,
                    show_face_outline=app_config.show_face_outline,
                )
            else:
                eye_result = eye_tracker.update(None)
                pose_result = head_pose_estimator.estimate_pose(None, width, height)

            now = time.monotonic()
            blink_result = blink_detector.update(
                eye_result.eye_state, timestamp=now
            )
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

            if frame_index % app_config.phone_inference_interval == 0:
                last_phone_result = phone_detector.detect_phone(frame)
                phone_tracking = phone_tracker.update(
                    last_phone_result.phone_detected
                    if last_phone_result.is_valid
                    else None,
                    timestamp=now,
                )
            frame_index += 1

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
                    pose_result.direction if pose_result.is_valid else HeadDirection.UNKNOWN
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
            alert_manager.trigger_alert(behaviour_result.state, timestamp=now)

            if app_config.show_phone_detection and last_phone_result.detections:
                draw_phone_detections(
                    frame,
                    last_phone_result.detections,
                    show_confidence=app_config.show_phone_confidence,
                )

            _draw_overlay(
                frame,
                processor.fps,
                detection.status,
                eye_result,
                blink_result,
                drowsiness_result,
                pose_result,
                distraction_result,
                phone_tracking,
                behaviour_result,
                alert_manager.current_alert,
                voice_muted=alert_manager.muted,
                show_ear_values=app_config.show_ear_values,
                show_eye_status=app_config.show_eye_status,
                show_drowsiness_status=app_config.show_drowsiness_status,
                show_closure_duration=app_config.show_closure_duration,
                show_blink_statistics=app_config.show_blink_statistics,
                show_head_pose=app_config.show_head_pose,
                show_head_direction=app_config.show_head_direction,
                show_distraction_status=app_config.show_distraction_status,
                show_phone_detection=app_config.show_phone_detection,
                show_behaviour_status=app_config.show_behaviour_status,
                show_visual_alerts=app_config.show_visual_alerts,
            )
            cv2.imshow(app_config.window_title, frame)
            remaining_ms = wait_delay_ms - round(
                (time.perf_counter() - loop_started_at) * 1000
            )
            key = cv2.waitKey(max(1, remaining_ms)) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("m"), ord("M")):
                alert_manager.set_muted(not alert_manager.muted)
    except (
        CameraError,
        FaceDetectionError,
        PhoneDetectorError,
        InvalidFrameError,
        cv2.error,
    ) as exc:
        print(f"FocusGuard AI stopped: {exc}", file=sys.stderr)
        exit_code = 1
    except KeyboardInterrupt:
        print("Interrupted; stopping the camera.", file=sys.stderr)
        exit_code = 130
    finally:
        try:
            phone_detector.close()
        except Exception as exc:
            print(f"Phone detector cleanup error: {exc}", file=sys.stderr)
            exit_code = 1
        try:
            face_detector.close()
        except Exception as exc:
            print(f"Face detector cleanup error: {exc}", file=sys.stderr)
            exit_code = 1
        try:
            camera.stop()
        except CameraError as exc:
            print(f"Camera cleanup error: {exc}", file=sys.stderr)
            exit_code = 1
        try:
            cv2.destroyAllWindows()
        except cv2.error as exc:
            print(f"Preview window cleanup error: {exc}", file=sys.stderr)
            exit_code = 1

    return exit_code


def run_gui(config: AppConfig | None = None) -> int:
    """Launch the PySide6 FocusGuard AI desktop dashboard."""
    from PySide6.QtWidgets import QApplication

    from interface.dashboard import FocusGuardDashboard

    app = QApplication.instance() or QApplication(sys.argv)
    window = FocusGuardDashboard(config=config or AppConfig())
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    if "--cv" in sys.argv:
        raise SystemExit(run())
    raise SystemExit(run_gui())
