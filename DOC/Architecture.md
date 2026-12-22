# FocusGuard AI — Architecture

**Document status:** Initial draft  
**Version:** 0.1

## 1. Architecture overview

FocusGuard AI is planned as a modular, local-first desktop application. The webcam frame is processed locally. Separate detection modules extract observations, a behaviour engine combines them, and the UI and alert system present the result.

### High-level flow

```mermaid
flowchart TD
    A[Webcam] --> B[Camera Service]
    B --> C[Frame Preprocessing]
    C --> D[Face Landmarker]
    C --> E[Phone Detector]
    D --> F[Eye Feature Extraction]
    D --> G[Head Pose Estimation]
    F --> H[Observation Builder]
    G --> H
    E --> H
    H --> I[Temporal Validator]
    I --> J[Behaviour Engine]
    J --> K[Alert Manager]
    J --> L[Session Statistics]
    K --> M[Desktop UI]
    L --> N[SQLite]
    L --> M
```

## 2. Application flow

1. User opens FocusGuard AI.
2. Application loads configuration and checks required model assets.
3. User grants permission and starts a camera session.
4. Camera service captures frames.
5. Frame preprocessing prepares data for detection modules.
6. Face landmarks are extracted when a face is present.
7. EAR and head pose are calculated from landmarks.
8. YOLO checks for a phone in the frame.
9. Observation data is passed to temporal validation and behaviour analysis.
10. The current state is sent to the UI and alert manager.
11. Session statistics are updated and stored locally.
12. User ends the session; camera resources are released and a summary is shown.

## 3. Module responsibilities

| Module | Responsibility |
|---|---|
| Camera service | Open, read, and release camera |
| Frame processor | Validate, flip, resize, and prepare captured frames |
| Face detector | Face presence and facial landmarks |
| Eye tracker | EAR calculation and eye-state estimate |
| Drowsiness estimator | Sustained eye-closure timing |
| Head-pose estimator | Yaw, pitch, and roll |
| Phone detector | Phone object detection and confidence |
| Observation builder | Create a consistent per-frame observation |
| Temporal validator | Smooth observations and apply duration rules |
| Behaviour engine | Select display state and preserve evidence |
| Alert manager | Visual/audio alerts and cooldowns |
| Session manager | Start/end sessions and track duration |
| Analytics | Aggregate time and event counts |
| Repository/database | Persist settings and session summaries |
| UI | Preview, status, controls, and reports |

## 4. Proposed folder and file structure

```text
FocusGuard-AI/
├── main.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── detection/
│   ├── __init__.py
│   ├── face_detection.py
│   ├── eye_tracking.py
│   ├── drowsiness_detection.py
│   ├── head_pose.py
│   └── phone_detection.py
│
├── core/
│   ├── __init__.py
│   ├── observation.py
│   ├── temporal_validator.py
│   ├── behaviour_engine.py
│   ├── focus_analyzer.py
│   └── alert_manager.py
│
├── services/
│   ├── __init__.py
│   ├── camera_service.py
│   ├── frame_processor.py
│   └── session_service.py
│
├── interface/
│   ├── __init__.py
│   ├── dashboard.py
│   └── components.py
│
├── database/
│   ├── __init__.py
│   ├── db.py
│   └── session_repository.py
│
├── analytics/
│   ├── __init__.py
│   ├── reports.py
│   └── visualizations.py
│
├── models/
│   └── README.md
│
├── assets/
│   ├── icons/
│   └── sounds/
│
├── tests/
│   ├── test_eye_tracking.py
│   ├── test_behaviour_engine.py
│   └── test_temporal_validator.py
│
└── logs/
```

The `models/` directory should contain model weights only when licensing and repository-size considerations permit. Large weights should normally be downloaded separately and excluded from Git.

### Phase 1 implementation

The webcam preview is started from `main.py` using settings in the root `config.py`. `CameraService` owns one OpenCV capture handle and releases it on shutdown. `FrameProcessor` validates frames, applies the configured horizontal flip, and measures processing FPS from elapsed time. The preview currently uses OpenCV HighGUI; the planned PySide6 dashboard remains out of scope until the desktop UI phase.

### Phase 2 implementation

`detection/face_detection.py` integrates Google MediaPipe Tasks Vision `FaceLandmarker` in `RunningMode.VIDEO` using `models/face_landmarker.task`:

- **Initialization:** `FaceDetection.initialize()` validates the model file path once at startup, configures `num_faces` and confidence thresholds from `config.py`, and raises `FaceDetectionModelError` if missing or invalid.
- **Landmark data flow:** `FrameProcessor.process()` supplies a contiguous BGR frame to `FaceDetection.detect_face()`, which converts BGR to RGB, wraps it in `mediapipe.Image(SRGB)`, and calls `detect_for_video()` with strictly monotonic millisecond timestamps.
- **Structured output:** Returns `FaceDetectionResult` with `DetectionStatus` (`INITIALIZING MODEL`, `FACE DETECTED`, `NO FACE DETECTED`, `MODEL ERROR`), `face_detected`, `LandmarkPoint(x, y, z)` tuple, and `timestamp_ms`. Stale landmarks are cleared immediately when no face is detected.
- **Region mapping & visualization:** `FACIAL_REGION_INDICES` defines verified `FaceLandmarksConnections` indices for `left_eye`, `right_eye`, `left_eyebrow`, `right_eyebrow`, `nose`, `mouth`, and `face_outline`, plus `LEFT_EYE_EAR_INDICES` and `RIGHT_EYE_EAR_INDICES` for Phase 3. `draw_face_landmarks()` validates normalized coordinates via `normalized_to_pixel()` before drawing configurable OpenCV overlays.

### Phase 3 implementation

Eye tracking and blink detection build directly on `FaceDetection` without altering camera capture or frame preprocessing:

- **Landmark definitions:** `detection/landmark_indices.py` centralizes `FACIAL_REGION_INDICES`, `FACE_OUTLINE_LOOP`, `LEFT_EYE_EAR_INDICES` (`362, 385, 387, 263, 373, 380`), and `RIGHT_EYE_EAR_INDICES` (`33, 160, 158, 133, 153, 144`).
- **EAR & eye classification:** `EyeTracker` in `detection/eye_tracking.py` extracts the 6-point eye subsets, computes left, right, and average EAR via `calculate_ear()`, and classifies `EyeState` (`OPEN`, `CLOSED`, `UNKNOWN`) using configurable hysteresis (`EAR_CLOSED_THRESHOLD`, `EAR_OPEN_THRESHOLD`). Missing faces or invalid coordinates reset state to `UNKNOWN` with `None` EAR values.
- **Blink detection:** `BlinkDetector` in `detection/blink_detection.py` tracks `OPEN -> CLOSED -> OPEN` transitions using monotonic timestamps, measures closure duration, counts valid blinks within `[MIN_BLINK_DURATION, MAX_BLINK_DURATION]`, computes average blink duration, and ignores prolonged closures or `UNKNOWN` interruptions.

### Phase 4 implementation

`detection/drowsiness_detection.py` adds behavioural drowsiness estimation on top of Phase 3 `EyeTracker` and `BlinkDetector` outputs:

- **Sustained closure tracking:** Measures continuous `CLOSED` duration from monotonic timestamps and transitions to `POSSIBLE_DROWSINESS` when reaching `DROWSINESS_CLOSURE_THRESHOLD`.
- **Repeated closure history:** Records events exceeding `MAX_BLINK_DURATION` in a rolling deque bounded by `DROWSINESS_ANALYSIS_WINDOW`, tracking event count, average duration, and maximum duration.
- **Blink pattern & recovery:** Reuses Phase 3 `BlinkDetectionResult` as supporting evidence only (never definitive proof). Requires continuous `OPEN` eyes for `RECOVERY_CONFIRMATION_DURATION` before returning from `POSSIBLE_DROWSINESS` to `NORMAL`.
- **Uncertainty safety:** Missing faces (`EyeState.UNKNOWN`), invalid EAR values (`NaN`/`Inf`), or non-finite timestamps immediately yield `DrowsinessState.UNKNOWN` and never treat missing data as open eyes.

### Phase 5 implementation

`detection/head_pose.py` and `detection/distraction_detection.py` add real-time head-pose estimation and sustained looking-away tracking:

- **Reference landmarks & `solvePnP`:** `HEAD_POSE_LANDMARK_INDICES` (`1, 152, 263, 33, 291, 61`) in `detection/landmark_indices.py` map to canonical 3D model points (`MODEL_3D_POINTS`, mm, camera frame `+X right, +Y down, +Z away`). `HeadPoseEstimator.estimate_pose()` uses `cv2.solvePnP(SOLVEPNP_ITERATIVE)`, `cv2.Rodrigues()`, and `cv2.RQDecomp3x3()` to compute yaw, pitch, and roll in degrees, applying optional neutral-pose offsets from `calibrate_neutral_pose()`.
- **Direction classification:** Classifies `FORWARD`, `LOOKING_LEFT`, `LOOKING_RIGHT`, `LOOKING_UP`, `LOOKING_DOWN`, `HEAD_TILT`, or `UNKNOWN` relative to `YAW_THRESHOLD`, `PITCH_THRESHOLD`, and `ROLL_THRESHOLD`.
- **Sustained looking-away tracking:** `DistractionDetector` tracks continuous non-`FORWARD` duration, ignores brief head movements below `DISTRACTION_DURATION_THRESHOLD`, requires `DISTRACTION_RECOVERY_DURATION` of `FORWARD` pose to return to `NORMAL`, and outputs `UNKNOWN` when head pose is unavailable.

### Phase 6 implementation

`detection/phone_detection.py` and `core/phone_detection_tracker.py` add local mobile-phone object detection and temporal validation:

- **Object detector:** `PhoneDetector` loads `models/phone_detector.pt` (official Ultralytics `yolo11n.pt`, AGPL-3.0) once at startup, auto-selects CUDA when available or falls back to CPU, resolves class IDs from `model.names` matching `PHONE_CLASS_NAME` (`{67: 'cell phone'}`), filters by `PHONE_CONFIDENCE_THRESHOLD`, and measures per-inference latency.
- **Temporal validator:** `PhoneDetectionTracker` maintains a rolling deque bounded by `PHONE_HISTORY_WINDOW`, confirms `PHONE_DETECTED` when the positive ratio meets `PHONE_CONFIRMATION_RATIO`, tracks detection duration, and resets to `UNKNOWN` when observations are unavailable.
- **Inference interval:** `main.py` runs YOLO every `PHONE_INFERENCE_INTERVAL` frames (`3` by default) to avoid running object detection on every frame.

### Phase 7 implementation

The `core/` package now combines all Phase 1–6 detections into validated behaviour states and cooldown-gated alerts:

- **Observation builder:** `core/observation.py` creates immutable `Observation` records with derived `ObservationQuality` (`GOOD`, `POOR`, `UNAVAILABLE`) without discarding underlying detector states or treating missing values as zero.
- **Temporal validation:** `core/temporal_validator.py` provides generic timestamp-based `TemporalValidator` confirmation (`STATE_CONFIRMATION_DURATION = 1.0s`) and recovery (`STATE_RECOVERY_DURATION = 1.0s`) windows to suppress single-frame flicker.
- **Behaviour engine:** `core/behaviour_engine.py` implements `BehaviourEngine` with explicit display priority (`AWAY` > `PHONE_DETECTED` > `POSSIBLE_DROWSINESS` > `DISTRACTED` > `FOCUSED` > `UNKNOWN`), preserves all `active_signals`, and emits `UNKNOWN` on insufficient or invalid evidence.
- **Alert manager:** `core/alert_manager.py` implements `AlertManager` with per-state cooldown (`ALERT_COOLDOWN = 10.0s`), mute toggle (`M` key in `main.py`), independent visual alert banners, non-blocking non-overlapping offline TTS via `pyttsx3`, and suppression of alerts for `UNKNOWN` and `FOCUSED`.

### Phase 8 implementation

Phase 8 completes the desktop application, local persistence, and session analytics:

- **Local SQLite database:** `database/db.py` (`Database`) and `database/session_repository.py` (`SessionRepository`, `SessionRecord`) store aggregate session durations, event counts, and persisted settings in `database/focusguard.db`. No frames, videos, or face images are stored.
- **Session service & analytics:** `services/session_service.py` accumulates elapsed durations per `BehaviourState` and transition counts. `analytics/reports.py` calculates `Focused Time / Valid Monitored Time * 100` (excluding `UNKNOWN`), summarizes session histories, formats durations, and exports CSV reports.
- **Desktop dashboard:** `interface/components.py` implements the `Design.md` dark-theme stylesheet and `StateBarChartWidget`. `interface/worker.py` (`MonitoringWorker(QThread)`) runs Phases 1–7 off the UI thread and emits thread-safe Qt signals. `interface/dashboard.py` (`FocusGuardDashboard`) provides Start, Stop, Mute, Settings, History/Analytics, CSV export, and clear error/alert banners.
- **Entry point:** `python main.py` launches the PySide6 dashboard; `python main.py --cv` preserves the OpenCV preview loop.

## 5. Technology stack

| Layer | Proposed technology | Use |
|---|---|---|
| Language | Python 3 | Application logic |
| Camera/video | OpenCV | Webcam capture and frame processing |
| Facial landmarks | MediaPipe Face Landmarker | Face and eye landmarks |
| Eye metrics | NumPy | EAR and geometric calculations |
| Head pose | OpenCV `solvePnP` | Pose estimation |
| Object detection | Ultralytics YOLO | Phone detection |
| Desktop UI | PySide6 (proposed) | Desktop interface |
| Local database | SQLite | Session and settings storage |
| Voice alerts | pyttsx3 or platform TTS | Optional speech alerts |
| Tests | pytest | Unit and integration tests |
| Version control | Git | Source control |

Pin tested dependency versions in `requirements.txt` after the first working installation. Do not assume all versions are mutually compatible.

## 6. Data contracts

### Observation

An observation should be a structured record with fields similar to:

```python
{
    "timestamp": 0.0,
    "face_present": True,
    "ear": None,
    "eye_state": "UNKNOWN",
    "yaw": None,
    "pitch": None,
    "roll": None,
    "phone_detected": False,
    "phone_confidence": 0.0,
    "quality": "GOOD"
}
```

Use actual timestamps in implementation. `None` means a measurement is unavailable, not zero.

### Behaviour result

```python
{
    "state": "UNKNOWN",
    "reason": "Insufficient reliable observations",
    "confidence": None,
    "since": None
}
```

Avoid inventing a combined probability unless it is calibrated and validated. Explain rule-based decisions through their evidence and duration.

## 7. Behaviour decision design

- Apply a face-absence grace period before `AWAY`.
- Validate phone detections across multiple frames or a time window.
- Distinguish blinks from sustained eye closure.
- Require sustained head-pose deviation before `DISTRACTED`.
- Use `UNKNOWN` for low-quality or conflicting observations.
- Preserve component observations even when one display state is selected.
- Keep thresholds and durations in configuration, not scattered through source files.

## 8. Performance design

- Start with a modest camera resolution and measure actual FPS.
- Avoid running expensive object detection on every frame if it harms responsiveness; use a configurable inference interval.
- Keep UI updates and speech output from blocking frame capture.
- Use bounded queues if processing is moved to worker threads.
- Measure CPU, GPU, RAM, and inference latency before optimizing.
- Provide a graceful fallback when GPU acceleration is unavailable.

## 9. Privacy and security architecture

- Process camera frames locally by default.
- Do not save frames, face crops, or video unless a future feature explicitly requires it and the user opts in.
- Store only the minimum session statistics needed.
- Make camera-active status visible.
- Provide a clear stop control.
- Do not transmit webcam data to external services.
- Keep logs free of image data and unnecessary personal information.
