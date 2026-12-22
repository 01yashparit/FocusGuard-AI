# FocusGuard AI Models

## MediaPipe Face Landmarker

- **Model file:** `face_landmarker.task`
- **Official source:** `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`
- **Project:** Google AI Edge MediaPipe (`google-ai-edge/mediapipe`)
- **License:** Apache License, Version 2.0

Used locally by FocusGuard AI via the MediaPipe Tasks Vision `FaceLandmarker` API (`RunningMode.VIDEO`).

## Ultralytics YOLO11n (Phone Detection)

- **Model file:** `phone_detector.pt` (official `yolo11n.pt`, 5.4 MB)
- **Official source:** `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt`
- **Class mapping:** `{67: 'cell phone'}` (verified from `model.names`, COCO 0-indexed)
- **License:** AGPL-3.0 (Ultralytics open-source license; commercial closed-source use requires an Ultralytics Enterprise License)

Used locally via `detection/phone_detection.py` (`PhoneDetector`).
