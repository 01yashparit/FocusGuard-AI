# FocusGuard AI — Project Memory

## Current status

- All 8 phases of the revised roadmap are implemented, unit-tested, and documented:
  - Phase 1: Webcam capture & OpenCV preview
  - Phase 2: MediaPipe Face Landmarker & facial landmarks
  - Phase 3: Eye tracking, EAR, and blink detection
  - Phase 4: Possible drowsiness estimation
  - Phase 5: Head-pose estimation (`cv2.solvePnP`) & sustained looking-away detection
  - Phase 6: YOLO11n phone detection & temporal tracker
  - Phase 7: Behaviour engine, temporal validation, visual & offline voice alerts
  - Phase 8: PySide6 desktop dashboard, SQLite database, session analytics, CSV export, final tests & docs
- Phase tracking and evidence are recorded in [Phase.md](./Phase.md).

## File structure

```text
FocusGuard AI/
├── main.py                       # Launches PySide6 dashboard (or --cv preview)
├── config.py                     # Centralized constants & validated AppConfig
├── requirements.txt              # Pinned Python dependencies
├── README.md                     # Setup, usage, and privacy overview
├── analytics/                    # Focus estimate, summaries, CSV export
├── core/                         # Observation, validator, behaviour, alerts, phone tracker
├── database/                     # SQLite schema & SessionRepository
├── detection/                    # Face, landmarks, eye, blink, drowsiness, head pose, distraction, phone
├── interface/                    # PySide6 dark theme, worker thread, dashboard dialogs
├── models/                       # face_landmarker.task (Apache 2.0), phone_detector.pt (AGPL-3.0)
├── services/                     # CameraService, FrameProcessor, SessionService
├── tests/                        # 15 unittest modules (55 tests)
└── DOC/                          # PRD, Architecture, Rules, Design, Phase, Memory
```

## Key technical decisions

- MediaPipe Tasks Vision `FaceLandmarker` (`RunningMode.VIDEO`) instead of deprecated `mp.solutions`.
- Ultralytics `yolo11n.pt` (`{67: 'cell phone'}`, AGPL-3.0) with dynamic class-name resolution and `PHONE_INFERENCE_INTERVAL = 3`.
- Non-blocking offline TTS via `pyttsx3` on a daemon worker thread with lock guard against overlapping speech (`espeak-ng` present on system).
- PySide6 widgets (`QThread` worker + Qt signals) following `Design.md` dark theme tokens and a lightweight `QPainter` bar chart.
- Local SQLite (`database/focusguard.db`) storing aggregate durations, counts, and settings only — never frames, videos, or face images.
- Operational focus estimate (`Focused Time / Valid Monitored Time * 100`) explicitly excludes `UNKNOWN` time and is labelled as observable behaviour only.

## Environment and commands

- Conda environment: `aiml` (Python 3.11.15)
- Run desktop dashboard: `conda activate aiml && python main.py`
- Run OpenCV preview mode: `conda activate aiml && python main.py --cv`
- Run unit tests: `conda activate aiml && python -m unittest discover -s tests -v`

## Verified results

- **Unit tests:** 55/55 passed in `0.320s` across all 15 test modules (including offscreen PySide6 dashboard, SQLite CRUD, error handling, session lifecycle, and CSV export).
- **Compile check:** `python -m compileall -q config.py main.py analytics core database detection interface services tests` exited with code `0`.
- **CPU/RAM/Latency benchmark (`1280x720`, 16 logical cores, CPU-only, after warmup):**
  - Process RSS: `57.0 MB` start → `998.3 MB` models loaded → `1049.9 MB` after 5 inference rounds.
  - CPU sample: `149.6%` across 16 cores.
  - MediaPipe Face Landmarker: avg **`10.6 ms`** (`[17.3, 5.7, 9.4, 11.1, 9.7] ms`).
  - YOLO11n: avg **`77.6 ms`** (`[98.2, 61.1, 82.0, 78.6, 68.0] ms`).
- Prior live webcam smoke test (Phases 1–5 at `1280x720`): `11.0 FPS` in the last 1s window (`5.6 avg FPS` including warmup).

## Known issues & pending improvements

- Live webcam FPS with the full Phase 1–8 pipeline and audible `pyttsx3`/`espeak-ng` output require interactive hardware verification when `/dev/video0` and audio output are connected.
- Detection thresholds (EAR, blink, drowsiness, head pose, phone confidence) are initial defaults and benefit from per-user calibration in varied lighting and glasses conditions.
- No GPU acceleration is currently configured on this machine (`torch==2.13.0+cpu`, MediaPipe XNNPACK CPU).
- Ultralytics YOLO weights are AGPL-3.0 licensed; commercial closed-source distribution requires an Enterprise License or switching to an alternatively licensed detector.
- Future improvements: interactive neutral-pose calibration button in the dashboard, configurable inference resolution, and optional packaged desktop installer.
