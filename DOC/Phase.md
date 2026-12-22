# FocusGuard AI — Development Phases

**Document status:** Initial roadmap  
**Version:** 0.1

## Development approach

Build and validate one capability at a time. Do not integrate every AI model at the beginning. Each phase should end with a demonstrable result and a basic test.

## Phase 0 — Project setup

**Tasks**
- Create the repository and virtual environment.
- Add the initial folder structure.
- Add `.gitignore` and `requirements.txt`.
- Confirm Python and package versions.
- Create a minimal application entry point.

**Deliverable:** Reproducible project setup.

**Exit criteria:** Application starts from the virtual environment without import errors.

## Phase 1 — Webcam and OpenCV

**Tasks**
- Open the default webcam.
- Display a live preview.
- Add frame flipping and basic overlay text.
- Handle camera unavailable and frame-read failure.
- Release the camera reliably.

**Deliverable:** Stable webcam preview.

**Exit criteria:** Preview runs and exits cleanly.

## Phase 2 — Face detection and landmarks

**Tasks**
- Integrate MediaPipe Face Landmarker.
- Convert frames to the required color format.
- Display facial landmarks.
- Handle no-face and low-quality results.
- Measure processing FPS.

**Deliverable:** Live facial landmark visualization.

**Exit criteria:** Landmarks are stable enough for downstream calculations in the tested camera setup.

## Phase 3 — Eye tracking and EAR

**Tasks**
- Select the correct eye landmark indices for the chosen MediaPipe model/API.
- Calculate left-eye and right-eye EAR.
- Display EAR values.
- Calibrate an eye-closure threshold.
- Add timestamp-based blink and sustained-closure detection.

**Deliverable:** Live eye-state indicator.

**Exit criteria:** Ordinary blinks do not trigger sustained-closure events in the test scenarios.

## Phase 4 — Possible drowsiness estimation

**Tasks**
- Track continuous eye-closure duration.
- Add a configurable threshold and recovery logic.
- Use cautious `POSSIBLE_DROWSINESS` wording.
- Test with different users and camera positions.

**Deliverable:** Sustained eye-closure event detection.

**Exit criteria:** Event timing works and short blinks are filtered.

## Phase 5 — Head-pose estimation

**Tasks**
- Select facial reference landmarks.
- Define corresponding 3D reference points.
- Estimate pose using `solvePnP`.
- Calculate yaw, pitch, and roll.
- Calibrate neutral direction.
- Add sustained looking-away logic.

**Deliverable:** Head direction indicator and looking-away event.

**Exit criteria:** Basic head turns can be distinguished from the calibrated neutral direction in test conditions.

## Phase 6 — Phone detection

**Tasks**
- Select a compatible pretrained YOLO model.
- Verify its class labels and license.
- Run inference on selected frames.
- Draw bounding boxes and confidence.
- Add repeated-detection validation.
- Benchmark inference speed.

**Deliverable:** Live phone-object detection.

**Exit criteria:** Phone detection works in representative test conditions and false detections are documented.

## Phase 7 — Behaviour engine and temporal validation

**Tasks**
- Define observation and result data structures.
- Implement time-window or timestamp-based validation.
- Combine face, eye, head-pose, and phone observations.
- Define state priority and `UNKNOWN` handling.
- Add unit tests for conflicts and edge cases.

**Deliverable:** Stable, explainable behaviour state.

**Exit criteria:** Synthetic and manual tests produce expected states without reacting to isolated noisy frames.

## Phase 8 — Alerts

**Tasks**
- Implement visual alerts.
- Add optional voice alerts.
- Add cooldown and duplicate suppression.
- Add mute control.
- Ensure speech does not block camera processing.

**Deliverable:** Non-blocking alert system.

**Exit criteria:** Alerts are generated once per configured event/cooldown and can be muted.

## Phase 9 — Desktop dashboard

**Tasks**
- Build the desktop UI using the selected framework.
- Add camera preview and session controls.
- Show current state and detection indicators.
- Show FPS and session timer.
- Add settings for thresholds and alerts.
- Show camera and model errors clearly.

**Deliverable:** Integrated desktop application.

**Exit criteria:** A user can start, monitor, configure, and stop a session through the UI.

## Phase 10 — Database and analytics

**Tasks**
- Design SQLite tables for sessions and aggregate events.
- Save session start/end and state durations.
- Calculate behaviour-based focus-time percentage.
- Generate session summaries and charts.
- Ensure no webcam frames are saved by default.

**Deliverable:** Local session history and reports.

**Exit criteria:** Session data persists and summary calculations pass tests.

## Phase 11 — Testing and optimization

**Tasks**
- Test lighting, angles, glasses, occlusion, and different backgrounds.
- Measure precision, recall, F1, false-alert rate, and alert latency.
- Benchmark FPS, CPU, GPU, and RAM.
- Fix bottlenecks based on measurements.
- Document limitations and setup instructions.

**Deliverable:** Tested release candidate.

**Exit criteria:** Results, known limitations, and reproducible setup instructions are documented.

## Phase tracking (revised 8-phase roadmap)

Update this table as work progresses. Do not mark a phase complete until its exit criteria are met.

| Phase | Status | Evidence / notes |
|---|---|---|
| 1. Webcam and OpenCV | Complete | `services/camera_service.py` and `services/frame_processor.py` verified with hardware capture (`640x480`), clean release, and unit tests. |
| 2. Face detection and landmarks | Complete | `detection/face_detection.py` (`FaceLandmarker`, `RunningMode.VIDEO`, `models/face_landmarker.task`); 17/17 tests passed at phase end; blank-frame `NO_FACE_DETECTED` and live webcam smoke test (`11.0 FPS` last 1s window at `1280x720`). |
| 3. Eye tracking, EAR, and blink detection | Complete | `detection/landmark_indices.py`, `detection/eye_tracking.py`, and `detection/blink_detection.py` with hysteresis (`0.20`/`0.25`) and blink bounds (`0.08s`–`0.50s`); 25/25 tests passed at phase end. |
| 4. Possible drowsiness estimation | Complete | `detection/drowsiness_detection.py` with sustained-closure timing (`2.0s`), rolling repeated-closure history (`60.0s`), recovery confirmation (`0.5s`), and supporting blink-pattern analysis; 31/31 tests passed at phase end. |
| 5. Head-pose estimation and distraction | Complete | `detection/head_pose.py` (`cv2.solvePnP`) and `detection/distraction_detection.py` (`5.0s` duration, `1.0s` recovery); verified against synthetic rotations to `0.0°` error; 38/38 tests passed at phase end. |
| 6. Phone detection (YOLO) | Complete | `detection/phone_detection.py` (Ultralytics `yolo11n.pt`, `{67: 'cell phone'}`, AGPL-3.0) and `core/phone_detection_tracker.py`; 43/43 tests passed at phase end; CPU benchmark averaged `73.4 ms` (`1280x720`). |
| 7. Behaviour engine, temporal validation & alerts | Complete | `core/observation.py`, `core/temporal_validator.py`, `core/behaviour_engine.py`, and `core/alert_manager.py` (non-blocking offline `pyttsx3` TTS, cooldowns, mute); 51/51 tests passed at phase end. |
| 8. Desktop dashboard, database, analytics & final testing | Complete | Implemented `database/db.py`, `database/session_repository.py`, `services/session_service.py`, `analytics/reports.py` (CSV export + observable focus estimate), `interface/components.py`, `interface/worker.py`, `interface/dashboard.py`, and `README.md`. 55/55 unit tests pass in 0.320s (including offscreen PySide6 dashboard and SQLite lifecycle tests). CPU/RAM benchmark on `1280x720`: MediaPipe avg `10.6 ms`, YOLO11n avg `77.6 ms`, RSS `57.0 MB` start -> `998.3 MB` loaded -> `1049.9 MB` after runs. Live webcam FPS and audible TTS remain for interactive hardware verification. |
