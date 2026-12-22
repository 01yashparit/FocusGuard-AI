#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "========================================"
echo "  FocusGuard AI - macOS Installer"
echo "========================================"

if command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN="python3.11"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
else
    echo "Error: python3 is not installed. Please install Python 3.11+ and retry."
    read -r -p "Press Enter to close..."
    exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
    echo "[1/4] Creating virtual environment (.venv) using ${PYTHON_BIN}..."
    "${PYTHON_BIN}" -m venv .venv
else
    echo "[1/4] Virtual environment (.venv) already exists."
fi

echo "[2/4] Upgrading pip and installing dependencies..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

mkdir -p models

if [ ! -f "models/face_landmarker.task" ]; then
    echo "[3/4] Downloading MediaPipe Face Landmarker model..."
    curl -fsSL -o models/face_landmarker.task \
        https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
else
    echo "[3/4] models/face_landmarker.task already present."
fi

if [ ! -f "models/phone_detector.pt" ]; then
    echo "[4/4] Downloading Ultralytics YOLO11n model..."
    curl -fsSL -o models/phone_detector.pt \
        https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt
else
    echo "[4/4] models/phone_detector.pt already present."
fi

echo ""
echo "Installation complete! Double-click scripts/run.command to launch FocusGuard AI."
read -r -p "Press Enter to close..."
