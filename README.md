# FocusGuard AI

FocusGuard AI is a local-first desktop study-monitoring application built with Python, OpenCV, MediaPipe Tasks Vision, Ultralytics YOLO, PySide6, and SQLite. It detects **observable behaviours** (face presence, eye closure, blink rate, head orientation, and visible mobile phones) during a study session, provides visual notifications and optional offline voice alerts, and stores aggregate session summaries locally.

> **Disclaimer:** FocusGuard AI estimates observable posture and behaviour indicators only. It does **not** measure actual cognitive attention, diagnose medical conditions (such as sleep disorders or fatigue), perform face recognition, or record/upload webcam video.

---

## Features

- **Real-time webcam capture & preprocessing** (`services/camera_service.py`, `services/frame_processor.py`)
- **Face detection & 478-landmark extraction** via MediaPipe Tasks Vision `FaceLandmarker` (`detection/face_detection.py`)
- **Eye tracking, EAR calculation & blink detection** with hysteresis and duration filtering (`detection/landmark_indices.py`, `detection/eye_tracking.py`, `detection/blink_detection.py`)
- **Sustained & repeated eye-closure estimation** (`POSSIBLE_DROWSINESS`) with recovery confirmation (`detection/drowsiness_detection.py`)
- **Head-pose estimation (`cv2.solvePnP`) & sustained looking-away detection** with neutral-pose calibration support (`detection/head_pose.py`, `detection/distraction_detection.py`)
- **Mobile phone detection** via Ultralytics YOLO11n with rolling-window temporal confirmation (`detection/phone_detection.py`, `core/phone_detection_tracker.py`)
- **Central Behaviour Analysis Engine & temporal validation** combining all signals with explicit priorities: `AWAY` > `PHONE_DETECTED` > `POSSIBLE_DROWSINESS` > `DISTRACTED` > `FOCUSED` > `UNKNOWN` (`core/observation.py`, `core/temporal_validator.py`, `core/behaviour_engine.py`)
- **Visual & optional non-blocking offline voice alerts** with cooldowns and mute control (`core/alert_manager.py`)
- **Dark-theme PySide6 desktop dashboard** with background worker thread, Settings dialog, session history table, bar chart, and CSV export (`interface/`, `database/`, `analytics/`, `services/session_service.py`)

---

## What Is Used (Tech Stack)

| Layer | Technology / Library | Version | Purpose |
|---|---|---|---|
| Language | Python | 3.11+ | Application logic |
| Video & Geometry | `opencv-python` | `5.0.0.93` | Webcam capture, frame processing, `solvePnP` head pose, `--cv` preview |
| Numerical Ops | `numpy` | `2.4.4` | Euclidean EAR math, matrices, image arrays |
| Facial Landmarks | `mediapipe` (Tasks Vision) | `1.5.0` | `FaceLandmarker` (`RunningMode.VIDEO`, 478 landmarks) |
| Phone Detection | `ultralytics` | `8.4.251` | YOLO11n object detection (COCO `{67: 'cell phone'}`) |
| Deep Learning Runtime | `torch` | `2.13.0` | PyTorch runtime for Ultralytics YOLO (CPU or CUDA) |
| Desktop UI | `PySide6` | `6.12.1` | Dark-theme desktop dashboard, worker `QThread`, dialogs, bar chart |
| Offline Voice (TTS) | `pyttsx3` | `2.99` | Non-blocking offline text-to-speech (`espeak-ng` on Linux) |
| Local Database | `sqlite3` (stdlib) | built-in | Session history, state durations, event counts, and settings |
| System Metrics | `psutil` | `7.2.2` | Optional CPU/RAM monitoring during benchmarking |

---

## Hardware Requirements

### Minimum (Basic Use — CPU Only)
- **CPU:** Modern 4-core x86_64 processor (AVX2 recommended)
- **RAM:** 4 GB system RAM (app uses ~1.0–1.1 GB RSS with MediaPipe + YOLO11n loaded)
- **Storage:** ~2 GB free (for Python packages, PyTorch, PySide6, and ~9 MB of model weights)
- **Camera:** Any USB or built-in webcam supporting 640×480 or 1280×720
- **Audio (optional):** Speakers/headphones + `espeak-ng` (Linux) for offline voice alerts
- **GPU:** Not required

### Recommended (Smooth Daily Use)
- **CPU:** 6–8+ core modern processor (e.g., Intel Core i5/i7 11th gen+ or AMD Ryzen 5/7 4000+)
- **RAM:** 8–16 GB system RAM
- **Camera:** 720p webcam with good, even front lighting
- **OS:** Linux (tested on Fedora with Python 3.11) or Windows 10/11

### Optional GPU Acceleration
- **GPU:** NVIDIA GPU with CUDA support (4 GB+ VRAM)
- Requires installing the CUDA-enabled build of `torch` instead of the CPU-only build. `PhoneDetector` automatically uses `cuda` when `torch.cuda.is_available()` is `True`.

---

## Performance by Hardware Tier

### Actually Measured on This Development Machine
Measured on CPU-only execution (`1280×720` frame, 16 logical CPU cores, `torch==2.13.0+cpu`, MediaPipe XNNPACK CPU, after 1 warmup pass):

| Metric | Measured Value |
|---|---|
| Process RAM at startup | `57.0 MB` RSS |
| Process RAM with models loaded | `998.3 MB` RSS |
| Process RAM after 5 inference rounds | `1049.9 MB` RSS |
| MediaPipe Face Landmarker latency | **`10.6 ms` avg** (`[17.3, 5.7, 9.4, 11.1, 9.7] ms`) |
| YOLO11n (`cell phone`) latency | **`77.6 ms` avg** (`[98.2, 61.1, 82.0, 78.6, 68.0] ms`) |
| CPU sample during benchmark | `149.6%` across 16 logical cores |
| Live webcam FPS (Phases 1–5, `1280×720`) | **`11.0 FPS`** (last 1s window; `5.6 FPS` avg including warmup) |

> **Tip:** YOLO runs every `PHONE_INFERENCE_INTERVAL` frames (default: `3`) so it does not run on every frame. Increasing `PHONE_INFERENCE_INTERVAL` (e.g., to `5` or `6`) or lowering camera resolution to `640×480` reduces CPU load noticeably.

### Expected Performance Across Hardware Tiers (Estimates)

> The figures below are **rough estimates** based on typical CPU/GPU throughput for MediaPipe + YOLO11n and have not been benchmarked on every tier.

| Hardware Tier | Typical Resolution | Recommended `PHONE_INFERENCE_INTERVAL` | Expected Combined FPS (Estimate) |
|---|---|---|---|
| Older Dual/Quad-core CPU (8 GB RAM, no GPU) | `640×480` | `5–8` | ~6–12 FPS |
| Modern 6–8 Core Laptop CPU (16 GB RAM, no GPU) | `1280×720` or `640×480` | `3–5` | ~10–20 FPS |
| Desktop 8+ Core CPU (16+ GB RAM, no GPU) | `1280×720` | `3` | ~15–25 FPS |
| Modern CPU + NVIDIA CUDA GPU (GTX 1650 / RTX 3050+) | `1280×720` | `2–3` | ~25–30+ FPS (camera-capped) |

---

## Quick Start (Install & Run Scripts)

All platform-specific helper scripts live in the [`scripts/`](scripts/) folder. They automatically create `.venv`, install `requirements.txt`, download both model weights if missing, and launch FocusGuard AI.

| OS | Install | Run Dashboard | Run `--cv` Preview |
|---|---|---|---|
| **Windows** | Double-click `scripts\install.bat` | Double-click `scripts\run.bat` | `scripts\run.bat --cv` |
| **Linux** | `chmod +x scripts/*.sh && ./scripts/install.sh` | `./scripts/run.sh` | `./scripts/run.sh --cv` |
| **macOS** | `chmod +x scripts/*.command` then double-click `scripts/install.command` | Double-click `scripts/run.command` | `./scripts/run.command --cv` |

> **macOS note:** On first double-click, if Gatekeeper blocks the script, right-click it → **Open** → **Open** (or run it directly from Terminal).

---

## Setup & Installation (Manual)

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd "FocusGuard AI"
```

### 2. Create and Activate a Virtual Environment

Recommended: Python **3.11** (tested with Python 3.11.15).

#### Option A — Using `venv` (No Conda required)

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt / CMD):**
```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
```

#### Option B — Using Conda (All OS)

```bash
conda create -n aiml python=3.11 -y
conda activate aiml
```

### 3. Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Offline Voice Alerts (OS-Specific Notes)

`pyttsx3` uses your operating system's built-in offline speech engine:

- **Linux (Fedora / Ubuntu / Debian):** Install `espeak-ng`:
  ```bash
  # Fedora
  sudo dnf install espeak-ng

  # Ubuntu / Debian
  sudo apt update && sudo apt install espeak-ng
  ```
- **Windows:** Uses built-in Windows SAPI5 — **no extra install needed**.
- **macOS:** Uses built-in macOS speech (`NSSpeechSynthesizer`) — **no extra install needed**.

> **Optional NVIDIA CUDA GPU (Linux / Windows):** To run YOLO on an NVIDIA GPU instead of CPU, install the matching CUDA PyTorch build from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/). `PhoneDetector` automatically switches to `cuda` when `torch.cuda.is_available()` is `True`.

### 5. Download Required Model Weights

Model weights are excluded from Git via `.gitignore` (see [models/README.md](models/README.md)). Download both files into `models/` before running the app:

#### A. MediaPipe Face Landmarker (`models/face_landmarker.task`)
- **Size:** ~3.6 MB
- **License:** Apache License, Version 2.0
- **Source:** Google MediaPipe Models (`float16`, v1)

**Linux / macOS:**
```bash
mkdir -p models
curl -fsSL -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

**Windows (PowerShell):**
```powershell
New-Item -ItemType Directory -Force -Path models | Out-Null
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" `
  -OutFile "models/face_landmarker.task"
```

#### B. Ultralytics YOLO11n (`models/phone_detector.pt`)
- **Size:** ~5.4 MB
- **Class mapping:** `{67: 'cell phone'}` (COCO 0-indexed, resolved dynamically from `model.names`)
- **License:** AGPL-3.0 (commercial closed-source distribution requires an Ultralytics Enterprise License)

**Linux / macOS:**
```bash
mkdir -p models
curl -fsSL -o models/phone_detector.pt \
  https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt
```

**Windows (PowerShell):**
```powershell
New-Item -ItemType Directory -Force -Path models | Out-Null
Invoke-WebRequest `
  -Uri "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt" `
  -OutFile "models/phone_detector.pt"
```

**Cross-platform Python alternative (works on Windows, macOS, and Linux):**
```bash
python -c "import pathlib, shutil; from ultralytics import YOLO; pathlib.Path('models').mkdir(exist_ok=True); YOLO('yolo11n.pt'); shutil.move('yolo11n.pt', 'models/phone_detector.pt')"
```

---

## Running the Application

Make sure your virtual environment (`venv` or `conda`) is activated first.

### Desktop Dashboard (Default — PySide6)

```bash
# Windows / macOS / Linux
python main.py
```

Controls:
- **Start Session** — Begins webcam capture, detection, and SQLite session tracking.
- **Stop Session** — Stops the worker thread cleanly, releases camera/models, and saves the session summary.
- **Mute Alerts / Unmute Alerts** — Toggles offline voice alerts without disabling visual alerts.
- **Settings** — Adjust camera index, EAR/drowsiness/yaw/phone thresholds, alert cooldown, and voice toggle (persisted in SQLite).
- **History / Analytics** — View past sessions, state-duration bar chart, observable focus-time estimate, and **Export CSV**.

### OpenCV Preview Mode (Lightweight)

```bash
# Windows / macOS / Linux
python main.py --cv
```

Hotkeys in `--cv` mode:
- `Q` or `ESC` — Exit cleanly
- `M` — Toggle voice alert mute

### Run Unit Tests

```bash
# Windows / macOS / Linux
python -m unittest discover -s tests -v
```

### Camera Permissions (OS-Specific)

- **Windows:** *Settings → Privacy & security → Camera* → enable **Let desktop apps access your camera**.
- **macOS:** *System Settings → Privacy & Security → Camera* → allow your terminal app (Terminal / iTerm / VS Code).
- **Linux:** Ensure your user is in the `video` group if `/dev/video0` fails to open (`sudo usermod -aG video $USER`, then log out and back in).

---

## Configuration

All default constants and validated `AppConfig` fields live in [config.py](config.py), including:

- Camera: `camera_index`, `camera_width`, `camera_height`, `horizontal_flip`, `target_display_fps`
- Face detection: `MEDIAPIPE_MODEL_PATH`, `NUM_FACES`, confidence thresholds
- Eye & blink: `EAR_CLOSED_THRESHOLD`, `EAR_OPEN_THRESHOLD`, `MIN_BLINK_DURATION`, `MAX_BLINK_DURATION`
- Drowsiness: `DROWSINESS_CLOSURE_THRESHOLD`, `DROWSINESS_ANALYSIS_WINDOW`, `REPEATED_CLOSURE_THRESHOLD`, `RECOVERY_CONFIRMATION_DURATION`
- Head pose & distraction: `YAW_THRESHOLD`, `PITCH_THRESHOLD`, `ROLL_THRESHOLD`, `DISTRACTION_DURATION_THRESHOLD`, `DISTRACTION_RECOVERY_DURATION`
- Phone detection: `YOLO_MODEL_PATH`, `PHONE_CLASS_NAME`, `PHONE_CONFIDENCE_THRESHOLD`, `PHONE_INFERENCE_INTERVAL`, `PHONE_HISTORY_WINDOW`, `PHONE_CONFIRMATION_RATIO`
- Behaviour & alerts: `STATE_CONFIRMATION_DURATION`, `STATE_RECOVERY_DURATION`, `ALERT_COOLDOWN`, `VOICE_ALERTS_ENABLED`
- Storage: `DATABASE_PATH` (`database/focusguard.db`), `EXPORTS_DIR` (`exports`)

Initial thresholds are experimental defaults and should be calibrated for your camera angle, lighting, and glasses.

---

## Project Structure

```text
FocusGuard AI/
├── main.py                       # Launches PySide6 dashboard (or --cv preview)
├── config.py                     # Centralized constants & validated AppConfig
├── requirements.txt              # Pinned Python dependencies
├── .gitignore                    # Excludes caches, venvs, weights, DB, exports
├── README.md                     # Setup, hardware, models, and usage guide
├── analytics/                    # Focus estimate, summaries, CSV export
├── core/                         # Observation, temporal validator, behaviour, alerts, phone tracker
├── database/                     # SQLite schema & SessionRepository
├── detection/                    # Face, landmarks, eye, blink, drowsiness, head pose, distraction, phone
├── interface/                    # PySide6 dark theme, worker thread, dashboard & dialogs
├── models/                       # Model weights (gitignored) + models/README.md
├── scripts/                      # OS install & run launchers (.bat, .sh, .command)
├── services/                     # CameraService, FrameProcessor, SessionService
├── tests/                        # 15 unittest modules (55 tests)
└── DOC/                          # PRD, Architecture, Rules, Design, Phase, Memory
```

---

## Privacy & Local Data

- All processing happens locally on your device; no frames are uploaded to any cloud service.
- No webcam footage, frames, or face images are saved by default.
- SQLite (`database/focusguard.db`) stores only session timestamps, aggregate state durations, event counts, and user settings.
- Operational focus-time estimate is calculated as `Focused Time / Valid Monitored Time × 100` (excluding `UNKNOWN` time) and represents observable posture indicators only.

---

## Troubleshooting

- **Camera index out of range / cannot open camera:** Close other apps using the webcam, check camera permissions, and try changing `Camera Index` in **Settings** (e.g., `0`, `1`, `2`).
- **Model file not found:** Download `face_landmarker.task` and `phone_detector.pt` into `models/` using the commands above.
- **No voice output on Linux:** Ensure `espeak-ng` is installed and system audio output is unmuted.
- **Slow FPS on CPU:** Lower `camera_width`/`camera_height` to `640×480` in `config.py` or increase `PHONE_INFERENCE_INTERVAL` (e.g., `5` or `6`).

---

## Documentation

- [DOC/PRD.md](DOC/PRD.md) — Product requirements & scope
- [DOC/Architecture.md](DOC/Architecture.md) — System design & module responsibilities
- [DOC/Rules.md](DOC/Rules.md) — Development, privacy & AI boundaries
- [DOC/Design.md](DOC/Design.md) — Dark-theme UI design tokens & layout
- [DOC/Phase.md](DOC/Phase.md) — Revised 8-phase roadmap & test evidence
- [DOC/Memory.md](DOC/Memory.md) — Project memory, decisions & known limitations
