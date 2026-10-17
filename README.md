# GestureInvisibility: Gesture-Based Invisibility for Google Meet

**GestureInvisibility** is a real-time computer-vision desktop application built with Python, OpenCV, and Google MediaPipe. The application detects a two-finger peace/Victory gesture via your webcam and dynamically removes the user from the video stream—revealing the background behind them—before routing the processed video stream to Google Meet using OBS Studio Virtual Camera.

This repository is built incrementally across 8 engineering stages.

---

## Current Status: Stage 2 Completed (Real-Time Peace Sign Detection)

### Implemented Features:
- **Webcam Acquisition Engine** (`src/camera.py`): DirectShow-optimized capture on Windows with automatic backend fallback, high-precision smoothed FPS calculation, and graceful resource release.
- **MediaPipe Gesture Recognition** (`src/gesture_detector.py`): Integrates Google MediaPipe's Gesture Recognizer Tasks API running synchronously in `RunningMode.VIDEO` with monotonic timestamp tracking.
- **Dual-Threshold Hysteresis Smoothing** (`GestureSmoother`): Prevents frame-to-frame flicker by requiring $N$ consecutive positive frames to activate (default 3 frames / ~100ms) and $M$ consecutive frames of absence to deactivate (default 5 frames / ~160ms).
- **Hand Skeleton & Landmark Visualization**: Renders 21 normalized hand keypoints and bone connections with custom OpenCV drawing, highlighting fingertips and turning vibrant green when the Peace sign is confirmed.
- **Dynamic Heads-Up Display (HUD)**: Features a top-center status badge (`[ PEACE SIGN DETECTED ]` vs `[ NO GESTURE ]`) alongside real-time FPS, resolution, and raw model confidence statistics.
- **Automated Test Suite**: 35 comprehensive headless unit tests covering settings validation, FPS smoothing, camera mock failures, hysteresis transitions, and model asset verification.

### Pending Stages (Not Yet Implemented):
- **Stage 3**: Real-time person segmentation model and binary mask generation.
- **Stage 4**: Background frame buffer capture, inpainting, and initial disappearance/reappearance effect.
- **Stage 5**: Gesture-controlled state management and performance optimizations.
- **Stage 6**: Virtual camera loopback stream via OBS Studio Virtual Camera.
- **Stage 7**: Google Meet end-to-end integration and latency optimization.
- **Stage 8**: Privacy safeguards, automated integration tests, and packaging.

---

## Model Provenance & Setup

Stage 2 utilizes Google's official MediaPipe Gesture Recognizer bundle:
- **Model Name**: `gesture_recognizer.task`
- **Official Source URL**: [https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task](https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task)
- **Local Storage Path**: `models/gesture_recognizer.task`
- **File Size**: 8,373,440 bytes (~8.37 MB)
- **Quantization**: Float16 CPU-optimized with TensorFlow Lite XNNPACK delegate.
- **Automated Management**: The application automatically checks for the existence and size of this model upon startup and downloads it if missing.

---

## Prerequisites

- **Operating System**: Windows 10 or Windows 11 (64-bit).
- **Python**: Python 3.11 (64-bit recommended).
- **Hardware**: Integrated webcam or external USB camera.

---

## Windows Setup Instructions

### 1. Open PowerShell or Command Prompt
Navigate to the project root directory:
```powershell
cd c:\Harini\Disappear_Meet
```

### 2. Activate the Virtual Environment
Activate the existing virtual environment in PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell displays an execution policy error, temporarily run: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`)*

Or if using standard Command Prompt (`cmd.exe`):
```cmd
.\.venv\Scripts\activate.bat
```

### 3. Install Stage 2 Dependencies
```powershell
python -m pip install -r requirements.txt
```

---

## Running Stage 2 (Live Peace Sign Detection)

Launch the interactive real-time application:
```powershell
python main.py
```

### How to Test the Victory / Peace Gesture
1. Face your webcam in a reasonably well-lit room.
2. Hold up your hand showing a clear **Peace / Victory sign** (index and middle fingers extended in a V-shape, thumb holding down ring and pinky fingers).
3. Observe the window:
   - Green skeleton lines and circles connect your hand joints.
   - The top badge switches from grey `[ NO GESTURE ]` to bright green `[ PEACE SIGN DETECTED ]`.
   - The HUD on the top-left displays `Raw: Victory (95%)`.
4. Lower or close your hand:
   - The status smoothly transitions back to `[ NO GESTURE ]` without flickering.

### Customizing Detection Parameters via CLI
```powershell
# Adjust temporal sensitivity (e.g., 2 frames to activate, 4 frames to deactivate)
python main.py --activation-frames 2 --deactivation-frames 4

# Select alternative camera or resolution
python main.py --camera-index 1 --width 1920 --height 1080

# Disable skeleton visualization for clean video
python main.py --no-landmarks

# Disable HUD overlay
python main.py --no-diagnostics
```

### Controlling the Application
- **Exit**: Press `Q` or `ESC` while the preview window is focused.
- **Close Button**: Click the standard Windows `[X]` window close button.

---

## Running Automated Tests

All tests run headlessly without physical hardware:
```powershell
pytest -v
```

This validates:
1. **No Hand Detected**: Stream returns `NO GESTURE` without exceptions.
2. **Victory Gesture Activation**: Transitions to `PEACE SIGN DETECTED` only after $N$ consecutive positive frames.
3. **Distractor Gestures**: Verifies `Closed_Fist`, `Pointing_Up`, `Open_Palm`, and `Thumb_Up` do not activate invisibility.
4. **Flicker Prevention**: 1-to-4 frame temporary dropouts (motion blur) do not cause state toggling.
5. **Sustained Absence Reset**: State cleanly returns to inactive when hand is removed for $\ge M$ frames.
6. **Resource Cleanup**: Verifies MediaPipe recognizer `close()` and OpenCV window destruction.

---

## Troubleshooting Common Issues

| Issue | Cause | Solution |
| :--- | :--- | :--- |
| **"Failed to open camera index 0"** | Camera occupied or privacy toggled off. | Close Zoom/Teams/Chrome and verify Windows Camera Privacy permissions. |
| **Low detection accuracy** | Poor lighting or backlight. | Ensure light illuminates your hand from the front, avoiding harsh shadows. |
| **Hand not detected** | Hand is too close or partially outside frame. | Position your hand within 0.5 to 1.5 meters from the camera lens. |
| **Flickering between states** | Hand is moving too quickly or jittering. | Increase `--deactivation-frames` (e.g. `--deactivation-frames 7`). |

---

## Known Computer-Vision Limitations (Stage 2)

1. **Backlighting and Extreme Exposure**: If backlit by a window, the hand appears in silhouette, preventing the landmark model from distinguishing extended fingers.
2. **Extreme Hand Angles / Edge Orientation**: The MediaPipe gesture model performs best when the palm faces the camera. A side-profile peace sign has lower confidence.
3. **Motion Blur**: Rapidly waving the hand creates pixel smearing. The hysteresis smoother mitigates this by bridging dropouts up to 5 frames.
4. **Ambiguous Gestures**: A loose "V" where the ring finger is partially uncurled can occasionally be classified as `Open_Palm` or `None`.
