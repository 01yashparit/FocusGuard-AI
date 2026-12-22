@echo off
setlocal EnableExtensions

cd /d "%~dp0.."

echo ========================================
echo   FocusGuard AI - Windows Installer
echo ========================================

if exist ".venv\Scripts\python.exe" (
    echo [1/4] Virtual environment .venv already exists.
) else (
    echo [1/4] Creating virtual environment .venv...
    where py >nul 2>nul
    if errorlevel 1 (
        python -m venv .venv
    ) else (
        py -3.11 -m venv .venv 2>nul
        if errorlevel 1 (
            py -3 -m venv .venv
        )
    )
    if errorlevel 1 (
        echo Failed to create virtual environment. Install Python 3.11+ and retry.
        pause
        exit /b 1
    )
)

echo [2/4] Upgrading pip and installing dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Dependency installation failed.
    pause
    exit /b 1
)

if not exist "models" mkdir "models"

if exist "models\face_landmarker.task" (
    echo [3/4] models\face_landmarker.task already present.
) else (
    echo [3/4] Downloading MediaPipe Face Landmarker model...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' -OutFile 'models\face_landmarker.task'"
    if errorlevel 1 (
        echo Failed to download face_landmarker.task.
        pause
        exit /b 1
    )
)

if exist "models\phone_detector.pt" (
    echo [4/4] models\phone_detector.pt already present.
) else (
    echo [4/4] Downloading Ultralytics YOLO11n model...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt' -OutFile 'models\phone_detector.pt'"
    if errorlevel 1 (
        echo Failed to download phone_detector.pt.
        pause
        exit /b 1
    )
)

echo.
echo Installation complete! Run scripts\run.bat to launch FocusGuard AI.
pause
