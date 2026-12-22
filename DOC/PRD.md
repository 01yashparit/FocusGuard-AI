# FocusGuard AI — Product Requirements Document (PRD)

**Document status:** Phases 1–8 implemented (desktop app complete)  
**Version:** 1.0  
**Project type:** AI-powered desktop study-monitoring application  
**Working title:** FocusGuard AI

## 1. Product overview

FocusGuard AI is a local desktop application that uses a webcam and computer-vision techniques to identify observable behaviours that may interrupt a study session. It combines facial landmark analysis, eye-closure estimation, head-pose estimation, and mobile-phone object detection. The application presents understandable status messages, optional voice alerts, and session statistics.

The product is a study-support tool. It does not measure a person's true attention, diagnose a medical condition, or guarantee that a person is studying.

## 2. Problem statement

Students can lose study time through phone use, extended periods away from the desk, looking away from their study area, or signs of tiredness. A lightweight assistant may help users notice these patterns and review their study sessions.

## 3. Goals

- Detect whether a face is visible in the webcam feed.
- Estimate eye openness and sustained eye closure.
- Estimate head orientation and identify sustained looking-away behaviour.
- Detect a visible mobile phone using an object-detection model.
- Combine observations into stable, explainable monitoring states.
- Show real-time visual status and optional voice alerts.
- Record session durations and event counts locally.
- Run primarily on the user's computer without uploading webcam footage.

## 4. Non-goals

- Measuring actual cognitive attention, intelligence, or learning outcomes.
- Medical diagnosis of sleep disorders, fatigue, or other conditions.
- Identifying users by face or performing emotion recognition.
- Recording, storing, or transmitting webcam video by default.
- Monitoring people without their knowledge and consent.
- Treating a visible phone or a single missed face-detection frame as proof of distraction.
- Providing academic surveillance or employee-performance scoring.

## 5. Target users

### Primary
- Students who study at a desk and want optional, self-directed feedback.
- Learners who want to review their study-session patterns.

### Secondary
- Developers and computer-vision learners exploring real-time detection.
- Educators or researchers evaluating a consent-based study-support prototype.

The first release is intended for individual, local use.

## 6. User stories

- As a student, I want to start and stop a monitoring session so I can review a defined study period.
- As a student, I want to see whether the camera detects my face so I can correct camera placement.
- As a student, I want the app to identify sustained eye closure without reacting to normal blinking.
- As a student, I want the app to identify sustained head turns without reacting to brief movements.
- As a student, I want a phone alert when a phone is repeatedly detected in view.
- As a student, I want to mute voice alerts and adjust thresholds.
- As a student, I want a session summary showing time classified into observable states.
- As a student, I want camera processing to remain local and video not to be saved by default.

## 7. Functional requirements

### FR-01: Camera management
- The user can select an available camera where supported.
- The user can start and stop the camera session.
- The app displays a clear camera-unavailable or frame-read error.
- The camera is released when the session ends or the application closes.

### FR-02: Face presence
- Detect whether a face is present in each usable frame.
- Use a configurable grace period before changing the state to `AWAY`.
- Brief detection failures must not immediately trigger an away alert.

### FR-03: Eye monitoring
- Extract eye landmarks.
- Calculate Eye Aspect Ratio (EAR) for both eyes and combine the values.
- Calibrate or configure the EAR threshold.
- Distinguish ordinary blinks from sustained eye closure using elapsed time.
- Use labels such as `EYES_CLOSED` or `POSSIBLE_DROWSINESS`; do not claim a medical diagnosis.

### FR-04: Head-pose estimation
- Estimate yaw, pitch, and roll from facial landmarks.
- Use configurable thresholds and a sustained-duration rule.
- Return `UNKNOWN` when landmark quality is insufficient.

### FR-05: Phone detection
- Run an object-detection model on selected frames.
- Identify the phone class and confidence score.
- Require repeated or temporally consistent detections before issuing an alert.
- A visible phone alone is not conclusive proof of phone use; the UI should use cautious wording such as `PHONE DETECTED`.

### FR-06: Behaviour analysis
- Combine face presence, eye state, head pose, and phone detections.
- Maintain independent observations as well as a single display state.
- Use a priority policy for the display state, with `AWAY` and confirmed phone detection taking precedence.
- Use `UNKNOWN` when evidence is conflicting or insufficient.
- Avoid describing the output as a definitive measure of attention.

### FR-07: Alerts
- Display a visual message for configured events.
- Support optional text-to-speech alerts.
- Add cooldowns so the same alert is not repeated continuously.
- Allow voice alerts to be muted.
- Do not block the video-processing loop while speaking.

### FR-08: Session statistics
- Track time in each observable state.
- Track event counts and alert counts.
- Calculate an operational focus-time percentage from time classified as `FOCUSED`.
- Clearly label this as a behaviour-based estimate, not a cognitive-attention score.

### FR-09: Local storage
- Store session metadata and aggregate event/statistic data locally.
- Do not store webcam frames or face images by default.
- Handle database failures without crashing the camera loop.

### FR-10: Dashboard
- Display camera preview, current state, detection indicators, and session timer.
- Display FPS and, where available, model confidence.
- Show clear warnings when detection quality is poor.

## 8. Proposed monitoring states

| State | Meaning | Required caution |
|---|---|---|
| `FOCUSED` | Face visible, eyes likely open, head within configured range, no sustained phone detection | Means observable indicators are consistent with the configured study posture; it does not prove attention |
| `DISTRACTED` | Head orientation remains outside configured range for a sustained interval | A head turn may be intentional or unrelated |
| `POSSIBLE_DROWSINESS` | Eye closure persists beyond a configured duration | Not a medical or sleep diagnosis |
| `PHONE_DETECTED` | Phone object detected consistently above confidence threshold | Does not prove the phone is being used |
| `AWAY` | No face detected beyond the grace period | Camera occlusion or poor lighting can cause this |
| `UNKNOWN` | Insufficient, missing, or conflicting evidence | Do not force a classification |

## 9. Non-functional requirements

- **Privacy:** Local processing by default; no video recording by default.
- **Reliability:** Handle camera loss, model errors, and database errors gracefully.
- **Performance:** Target smooth real-time operation on supported hardware; benchmark before setting a guaranteed FPS.
- **Usability:** Clear status labels, readable contrast, and easy session controls.
- **Maintainability:** Separate detection, behaviour, alert, UI, and persistence modules.
- **Configurability:** Thresholds, durations, camera selection, and alert settings should be configurable.
- **Accessibility:** Provide visual alerts as an alternative to audio alerts.

## 10. Initial acceptance criteria

- The app can open and release a webcam reliably.
- Face landmarks can be displayed when a face is visible.
- EAR values are calculated and can be inspected during testing.
- Normal blinks do not immediately trigger drowsiness alerts.
- Head turns and phone detections are validated over time.
- Missing face detection for one frame does not immediately mark the user away.
- Alerts have cooldowns and can be muted.
- A session summary can be generated without saving video.
- Errors are logged with useful context and do not expose private image data.

## 11. Assumptions and open decisions

- Initial platform: Fedora Linux desktop; portability to Windows can be considered later.
- Initial interface: desktop UI, with the exact framework to be confirmed during the architecture phase.
- Candidate libraries: Python, OpenCV, MediaPipe, Ultralytics YOLO, NumPy, SQLite, and a text-to-speech library.
- Model choice, supported camera resolutions, performance targets, and thresholds must be validated experimentally.
- The first milestone is a working webcam preview, followed by facial landmark extraction.

## 12. Success measures

- Detection precision/recall measured on a consented test set.
- False-alert rate during ordinary blinking and brief head movement.
- Median alert latency after a sustained event.
- Stable FPS and resource use on the target machine.
- Successful session completion and summary generation.
- No unintended webcam-video persistence or network transmission.
