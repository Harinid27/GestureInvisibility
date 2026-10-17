# GestureInvisibility: Gesture-Based Invisibility for Google Meet

**GestureInvisibility** is a real-time computer-vision desktop application built with Python and OpenCV. The application detects a two-finger peace/Victory gesture via your webcam and dynamically removes the user from the video stream—revealing the background behind them—before routing the processed video stream to Google Meet using OBS Studio Virtual Camera.

This repository is built incrementally across 8 engineering stages.

---

## Current Status: Stage 1 Completed

### Implemented in Stage 1:
- Clean, modular project structure separating configuration, camera management, and application logic.
- DirectShow-optimized webcam acquisition engine (`src/camera.py`) with automatic backend fallback.
- Real-time diagnostic heads-up display (HUD) showing smoothed FPS, camera resolution, and mode status.
- Safe resource release mechanisms (context managers and `finally` blocks) to guarantee webcam hardware is released.
- Headless automated unit test suite (`pytest`) covering configuration validation, FPS calculation, and diagnostic rendering.

### Pending Stages (Not Yet Implemented in Stage 1):
- **Stage 2**: MediaPipe hand-landmark detection and Peace/Victory gesture recognition.
- **Stage 3**: Real-time person segmentation model and binary mask generation.
- **Stage 4**: Background frame buffer capture, inpainting, and initial disappearance/reappearance effect.
- **Stage 5**: Temporal smoothing and multi-frame gesture confirmation to eliminate flicker.
- **Stage 6**: Virtual camera loopback stream via OBS Studio Virtual Camera.
- **Stage 7**: Google Meet end-to-end integration and latency optimization.
- **Stage 8**: Privacy safeguards, automated integration tests, and packaging.

---

## Prerequisites

- **Operating System**: Windows 10 or Windows 11 (64-bit).
- **Python**: Python 3.11 (64-bit recommended for compatibility with upcoming MediaPipe and computer-vision libraries).
- **Hardware**: An integrated webcam or external USB camera.

---

## Windows Setup Instructions

### 1. Open PowerShell or Command Prompt
Navigate to the project root directory:
```powershell
cd c:\Harini\Disappear_Meet
```

### 2. Create and Activate the Virtual Environment
Create a dedicated virtual environment using Python 3.11:
```powershell
py -3.11 -m venv .venv
```

Activate the environment in PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell displays an `Execution_Policies` restriction, temporarily run: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`)*

Or if using standard Windows Command Prompt (`cmd.exe`):
```cmd
.\.venv\Scripts\activate.bat
```

### 3. Install Stage 1 Dependencies
Install the required packages using the virtual environment's pip:
```powershell
python -m pip install -r requirements.txt
```

---

## Running the Webcam Test

To launch the live webcam preview and verify your camera and OpenCV installation:
```powershell
python main.py
```

### Command-Line Arguments
You can customize the camera index, resolution, or target framerate directly from the command line:
```powershell
# Select an alternative camera (e.g., external USB camera at index 1)
python main.py --camera-index 1

# Request Full HD resolution (1080p)
python main.py --width 1920 --height 1080

# Disable the diagnostic HUD overlay
python main.py --no-diagnostics
```

### Controlling the Application
- **Exit**: Press the `Q` key or the `ESC` key while the preview window is focused.
- **Close Button**: You can also click the standard Windows `[X]` close button on the preview window.

---

## Running the Automated Tests

Unit tests are written with `pytest` and run headlessly (no physical camera or display required):
```powershell
pytest -v
```

This tests:
1. Configuration dataclass validation (preventing negative resolutions, empty window titles, invalid indices).
2. Environment variable overrides.
3. FPS counter calculations using simulated millisecond timestamps.
4. Safe error handling when camera hardware is unavailable or fails to open.
5. Diagnostic image drawing and alpha blending routines.

---

## Troubleshooting Common Webcam Issues on Windows

| Issue | Cause | Solution |
| :--- | :--- | :--- |
| **"Failed to open camera index 0"** | Another app is using the webcam. | Close Zoom, Microsoft Teams, Skype, Discord, or web browsers using the camera. |
| **"Failed to open camera index 0"** | Windows camera privacy permissions are disabled. | Open **Windows Settings > Privacy & security > Camera**, and toggle **"Let desktop apps access your camera"** to **ON**. |
| **Black screen or empty frames** | Hardware camera shutter or privacy switch is closed. | Check if your laptop has a physical webcam slider or hotkey (e.g., F8 / F10) that disables the lens. |
| **Wrong camera opens** | An external or virtual camera is mapped to index 0. | Run `python main.py --camera-index 1` (or index 2) to target your preferred physical camera. |
| **Slow startup / 10s delay** | Windows Media Foundation (MSMF) initialization lag. | The application defaults to DirectShow (`cv2.CAP_DSHOW`) on Windows to resolve this. Ensure Windows drivers are up-to-date. |

---

## Project Architecture (Stage 1)

```
c:\Harini\Disappear_Meet\
│
├── .gitignore               # Excludes bytecode, venv, caches, and temp artifacts
├── requirements.txt         # Stage 1 core dependencies (opencv-python, numpy, pytest)
├── README.md                # Project documentation and quickstart guide
├── main.py                  # CLI entry point, preview loop, and signal handling
│
├── config/
│   ├── __init__.py          # Exports configuration objects
│   └── settings.py          # Validated CameraSettings dataclass and env overrides
│
├── src/
│   ├── __init__.py          # Exports core camera abstractions
│   └── camera.py            # CameraManager, DirectShow acquisition, FPSCounter, diagnostics HUD
│
└── tests/
    ├── __init__.py          # Test suite package
    ├── test_settings.py     # Configuration & validation tests
    └── test_camera.py       # Headless camera, FPS, and HUD tests
```
