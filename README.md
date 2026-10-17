# GestureInvisibility: Gesture-Based Invisibility for Google Meet

**GestureInvisibility** is a real-time computer-vision desktop application built with Python, OpenCV, and Google MediaPipe. The application detects a two-finger peace/Victory gesture via your webcam and dynamically removes the user from the video stream—revealing the background behind them—before routing the processed video stream to Google Meet using OBS Studio Virtual Camera.

This repository is built incrementally across 8 engineering stages.

---

## Current Status: Stage 3 Completed (Real-Time AI Person Segmentation)

### Implemented Features:
- **Webcam Acquisition Engine** (`src/camera.py`): DirectShow-optimized capture on Windows with automatic backend fallback, high-precision smoothed FPS calculation, and graceful resource release.
- **MediaPipe Gesture Recognition** (`src/gesture_detector.py`): Integrates Google MediaPipe's Gesture Recognizer Tasks API running in `VIDEO` mode with monotonic timestamp tracking.
- **Dual-Threshold Hysteresis Smoothing** (`GestureSmoother`): Prevents gesture flickering by requiring $N$ consecutive positive frames to activate (default 3 frames) and $M$ consecutive frames of absence to deactivate (default 5 frames).
- **AI Person Segmentation Engine** (`src/person_segmenter.py`): Integrates MediaPipe's `ImageSegmenter` Tasks API with the landscape-optimized Selfie Segmenter model (`selfie_segmenter_landscape.tflite`) to produce real-time per-pixel body segmentations.
- **Multi-View Inspection Dashboard (Triptych)**: Simultaneously displays:
  1. **Live Camera Feed**: Webcam video with real-time hand skeleton keypoints and comprehensive HUD.
  2. **Person Binary Mask**: Grayscale mask where the person is white (`255`) and the background is black (`0`).
  3. **Segmentation Overlay**: Semi-transparent colored tint (bright mint green) with anti-aliased silhouette boundary contours for inspecting hair, hands, and shoulder boundaries.
- **Interactive Keyboard Controls**:
  - `V` / `v`: Cycle view modes (`Triptych` -> `Live` -> `Mask` -> `Overlay`).
  - `+` / `-`: Dynamically adjust segmentation confidence threshold in real time (increments of $0.05$).
  - `Q` / `ESC`: Clean exit and hardware release.
- **Automated Test Suite**: 46 comprehensive headless unit tests covering settings validation, FPS smoothing, camera mock failures, hysteresis transitions, mask dimensions, value ranges, and triptych dashboard composition.

### Pending Stages (Not Yet Implemented):
- **Stage 4**: Background frame buffer capture, inpainting, and initial disappearance/reappearance effect.
- **Stage 5**: Gesture-controlled state management and performance optimizations.
- **Stage 6**: Virtual camera loopback stream via OBS Studio Virtual Camera.
- **Stage 7**: Google Meet end-to-end integration and latency optimization.
- **Stage 8**: Privacy safeguards, automated integration tests, and packaging.

---

## Models & Provenance

Both AI models run locally on CPU with zero cloud transmission:

| Model | Purpose | Official Source URL | Local File | Size |
| :--- | :--- | :--- | :--- | :--- |
| **Gesture Recognizer** | 21 3D Hand Landmarks & Victory Gesture | [Google Cloud Storage](https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task) | `models/gesture_recognizer.task` | ~8.37 MB |
| **Selfie Segmenter (Landscape)** | Per-Pixel Person Segmentation | [Google Cloud Storage](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite) | `models/selfie_segmenter_landscape.tflite` | ~250 KB |

*Note: The application automatically verifies local model files on startup and downloads them from the official Google URLs if missing.*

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
```powershell
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell displays an execution policy error, temporarily run: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`)*

Or if using standard Command Prompt (`cmd.exe`):
```cmd
.\.venv\Scripts\activate.bat
```

### 3. Install Dependencies
```powershell
python -m pip install -r requirements.txt
```

---

## Running Stage 3 (Person Segmentation & Gesture Dashboard)

Launch the interactive real-time application:
```powershell
python main.py
```
*(Or run `.\run.bat` or `.\run.ps1`)*

### Interactive Controls
- **Toggle View (`V` key)**: Switch between:
  - `TRIPTYCH` (Default): All 3 panels displayed side-by-side.
  - `LIVE`: Full-resolution camera feed with hand tracking HUD.
  - `MASK`: Full-resolution grayscale person mask.
  - `OVERLAY`: Full-resolution color tint overlay.
- **Adjust Threshold (`+` / `-` keys)**: Increase or decrease the segmentation confidence threshold (default `0.50`).
- **Exit (`Q` or `ESC` key)**: Safely closes the stream and releases the webcam.

---

## What is Person Segmentation?

Person segmentation (or semantic selfie segmentation) is a computer-vision technique where a neural network classifies **every individual pixel** in an image as either belonging to a human body or belonging to the background environment:

```text
Input Frame [720, 1280, 3]  ==>  Neural Network  ==>  Confidence Mask [720, 1280]  ==>  Binary Mask [720, 1280]
     (RGB Pixels)               (MobileNetV3)          (Probabilities 0.0 - 1.0)        (0 = Back, 255 = Person)
```

### Why Confidence Masks Differ From Binary Boundaries
MediaPipe's segmentation model produces a **continuous confidence score** ($P \in [0.0, 1.0]$) per pixel:
- Pixels in the core of the torso have confidence near $0.99$.
- Empty background wall pixels have confidence near $0.01$.
- Boundary pixels (hair strands, finger edges, loose fabric) have intermediate values (e.g., $0.4 - 0.7$).

By applying a threshold $T$ (default $0.5$):
$$\text{Mask}(x, y) = \begin{cases} 255 & \text{if } P(x, y) \ge T \\ 0 & \text{otherwise} \end{cases}$$

---

## Inspecting Segmentation Quality Around Key Regions

When viewing the 3-panel dashboard (`python main.py`), look closely at:
1. **Hair & Head Silhouette**: Fine hairs can exhibit semi-transparency or pixel fringing. Adjusting threshold with `+` / `-` lets you see how hair edges soften or tighten.
2. **Shoulders & Clothing**: If your shirt color is nearly identical to your background wall, low-contrast edges can occasionally indent.
3. **Hands & Fingers**: When showing the Peace sign, verify that extended fingers are cleanly included inside the white mask without clipping.
4. **Arm-to-Torso Negative Space**: Observe the background visible in the gap between your arm and side; the model should correctly mark that gap as black background ($0$).

---

## Running Automated Tests

All tests run headlessly without physical hardware:
```powershell
pytest -v
```

This runs **46 automated tests** validating:
1. Mask spatial dimensions and alignment with arbitrary frame resolutions.
2. Mask value ranges (`float32` in $[0.0, 1.0]$, `uint8` in $\{0, 255\}$).
3. Robust handling of missing, empty, or malformed input frames.
4. Dynamic thresholding behavior across various confidence cutoffs ($0.2, 0.5, 0.8$).
5. Overlay blending, boundary contour tracing, and non-mutation of input arrays.
6. 3-panel Triptych horizontal compositing and header rendering.
7. Model file caching and download error handling.
8. Stage 1 camera settings, FPS counter, and Stage 2 gesture smoother hysteresis.

---

## Known Computer-Vision Limitations (Stage 3)

1. **Low Contrast / Similar Clothing**: If wearing a black shirt against a black chair or dark background, boundary discrimination is reduced.
2. **Loose Fabric & Extreme Motion**: Rapid movement introduces motion blur, softening edge certainty for 1–2 frames.
3. **Fine Hair Strands**: Ultra-thin individual hair strands cannot be captured at the model's internal inference resolution without slight haloing.
