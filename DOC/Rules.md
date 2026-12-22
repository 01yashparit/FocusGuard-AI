# FocusGuard AI — Development Rules

**Document status:** Initial draft  
**Version:** 0.1

## 1. Core development principles

1. Build small, testable modules.
2. Keep camera, detection, behaviour, alerts, database, and UI responsibilities separate.
3. Prefer readable and maintainable code over premature optimization.
4. Make behaviour decisions explainable.
5. Treat uncertain detections as uncertain; do not force a state.
6. Keep webcam processing local by default.
7. Test each module before integrating it.

## 2. Technology and library rules

- Use Python as the primary language.
- Use OpenCV for camera capture and image processing.
- Use MediaPipe Tasks Vision (`mediapipe.tasks.python.vision`) for facial landmark extraction; do not use deprecated `mp.solutions` APIs.
- Source facial landmark region indices from verified MediaPipe `FaceLandmarksConnections` topology rather than inventing indices.
- Use NumPy for numerical calculations.
- Use OpenCV `solvePnP` for the initial head-pose implementation.
- Treat head-pose direction strictly as observable orientation, never as proof of mental distraction.
- Resolve object-detection class IDs dynamically from the loaded model's `names` mapping rather than hardcoding dataset class numbers.
- Never trigger visual or voice alerts for `UNKNOWN`, and always keep voice output non-blocking and non-overlapping.
- Run camera capture and AI model inference on a worker thread (`QThread`) in the desktop UI so Qt event handling stays responsive.
- Use Ultralytics YOLO for the initial phone-detection experiment, subject to model and package licensing review.
- Use SQLite for local structured session data.
- Use PySide6 only when the desktop UI phase begins.
- Use one library for each responsibility unless there is a documented reason to add another.
- Pin and test dependency versions; do not upgrade all dependencies without checking compatibility.
- Do not add heavyweight packages before a feature needs them.

## 3. Code quality rules

- Use descriptive names and type hints for public functions.
- Keep functions focused and reasonably short.
- Avoid global mutable state.
- Put thresholds, durations, camera settings, and model paths in `config.py` or a dedicated configuration structure.
- Use enums or documented constants for behaviour states.
- Represent unavailable measurements with `None` or an explicit unknown value; never silently treat missing data as zero.
- Add docstrings to non-trivial public classes and functions.
- Keep UI code out of detection algorithms.
- Do not duplicate EAR, timing, or alert logic across modules.

## 4. Computer-vision rules

- Convert BGR to RGB when required by the selected model API.
- Check that frames and landmarks are valid before calculations.
- Handle face-not-detected cases explicitly.
- Calibrate EAR thresholds for camera placement and users; do not treat example values as universal.
- Use elapsed time or timestamps for duration logic rather than assuming a fixed FPS.
- Apply smoothing or temporal validation to reduce one-frame false positives.
- Do not interpret a single blink as drowsiness.
- Do not interpret one head turn as distraction.
- Do not interpret a single phone bounding box as confirmed phone use.
- Use confidence thresholds and test them against representative conditions.
- Handle poor lighting, occlusion, glasses, camera movement, and multiple faces as limitations or explicit quality states.

## 5. Behaviour and AI boundaries

- The system estimates observable behaviour, not actual mental attention.
- Never claim to diagnose sleep disorders, fatigue, or medical conditions.
- Use recovery confirmation before clearing `POSSIBLE_DROWSINESS` to prevent rapid state switching from single-frame noise.
- Prefer wording such as `POSSIBLE_DROWSINESS` over `SLEEPING` when evidence is only eye closure.
- Prefer `PHONE_DETECTED` over asserting that the student is using a phone.
- Do not infer emotion, motivation, honesty, intelligence, or academic performance.
- Do not identify or recognize a person's identity.
- Do not use the system for covert monitoring.
- Do not rank or punish users based on the generated score.
- Make the meaning and limitations of the focus-time percentage visible in the UI.

## 6. Error handling rules

- Check camera availability before entering the processing loop.
- Handle camera read failures and camera disconnection.
- Release camera resources in `finally` blocks or equivalent guaranteed cleanup.
- Handle missing or incompatible model files with a clear setup message.
- Catch expected model-inference exceptions at module boundaries and log useful context.
- Do not use broad silent `except: pass` blocks.
- Do not continue with corrupted or invalid observations as if they were valid.
- Handle database errors separately from camera processing so a storage failure does not unnecessarily terminate detection.
- Keep the UI responsive when voice output or inference is slow.
- Log errors with timestamps and module names; avoid logging raw frames or sensitive data.

## 7. Performance rules

- Measure FPS and inference latency before optimizing.
- Begin with a camera resolution appropriate for the target hardware.
- Consider running YOLO less frequently than lightweight landmark calculations.
- Avoid unnecessary frame copies and repeated model initialization.
- Load models once during application startup, not once per frame.
- Use bounded queues if worker threads are introduced.
- Do not promise a fixed FPS until measured on the target device.

## 8. Privacy and data rules

- Do not record webcam video by default.
- Do not save facial images or face embeddings.
- Do not send camera frames to cloud APIs.
- Store only necessary aggregate session data.
- Explain what is stored and where.
- Provide user-controlled session start and stop.
- Do not add hidden background monitoring or automatic startup monitoring.

## 9. Git and repository rules

- Keep `.venv/`, caches, logs, local databases, and large model weights out of Git unless explicitly required.
- Use `.gitignore`.
- Do not commit credentials, tokens, personal recordings, or private data.
- Make focused commits with clear messages.
- Update documentation when architecture, commands, or behaviour change.
- Do not commit code that has not at least passed its relevant basic test.

## 10. Testing rules

- Unit-test EAR calculations with known point coordinates.
- Test temporal validation with synthetic timestamped observations.
- Test behaviour priority and `UNKNOWN` cases.
- Test camera-unavailable and model-file-missing errors.
- Test alert cooldown and mute behaviour.
- Test session-statistic calculations.
- Test under different lighting, camera angles, glasses, and backgrounds with consent.
- Report precision, recall, F1, false-alert rate, and latency where applicable.

## 11. AI coding assistant rules

When an AI coding assistant contributes to this repository, it must:

1. Read `PRD.md`, `Architecture.md`, `Rules.md`, and `Phase.md` before making significant changes.
2. Inspect existing files before editing them.
3. Preserve working behaviour unless a change is requested.
4. Avoid replacing whole modules when a small patch is sufficient.
5. Never invent test results, performance numbers, or completed features.
6. Explain new dependencies and why they are needed.
7. Run relevant tests or clearly state when tests were not run.
8. Update documentation when a decision changes.
9. Ask before adding cloud services, telemetry, recording, identity recognition, or other privacy-impacting features.
10. Keep `Memory.md` updated once that file is introduced and the project has meaningful progress to record.

## 12. Definition of done

A feature is complete only when:
- Its expected behaviour is implemented.
- Expected failure cases are handled.
- Relevant tests pass, or untested areas are explicitly identified.
- Configuration and user-facing wording are documented.
- Privacy implications are considered.
- No unrelated existing functionality is broken.
