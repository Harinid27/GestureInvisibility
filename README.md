# GestureInvisibility: Gesture-Based Invisibility for Google Meet

**GestureInvisibility** is a real-time computer-vision desktop application built with Python, OpenCV, and Google MediaPipe. The application detects a two-finger peace/Victory gesture via your webcam and dynamically removes the user from the video stream—revealing the background behind them—before routing the processed video stream to Google Meet using OBS Studio Virtual Camera.

This repository is built incrementally across 8 engineering stages.

---

## Current Status: Stage 4 Completed (Background Capture & Real-Time Disappearance Effect)

### Implemented Features (Stages 1 to 4):
- **Webcam Acquisition Engine** (`src/camera.py`): DirectShow-optimized capture on Windows with automatic backend fallback, high-precision smoothed FPS calculation, and graceful resource release.
- **MediaPipe Gesture Recognition** (`src/gesture_detector.py`): Integrates Google MediaPipe's Gesture Recognizer Tasks API running in `VIDEO` mode with monotonic timestamp tracking.
- **Dual-Threshold Hysteresis Smoothing** (`GestureSmoother`): Prevents gesture flickering by requiring $N$ consecutive positive frames to activate (default 3 frames) and $M$ consecutive frames of absence to deactivate (default 5 frames).
- **AI Person Segmentation Engine** (`src/person_segmenter.py`): Integrates MediaPipe's `ImageSegmenter` Tasks API with the landscape-optimized Selfie Segmenter model (`selfie_segmenter_landscape.tflite`) to produce real-time per-pixel body segmentations.
- **Background Acquisition & Storage Engine** (`src/background_manager.py`):
  - Captures an empty background frame before sitting down (`B` key).
  - Validates image dimensions, channels, and non-empty pixel buffers.
  - Automatically persists the background to `data/captured_background.jpg` so users do not need to recapture on every run.
  - Dynamically resizes the background buffer if the webcam resolution changes.
  - Defensively tracks state (`CAPTURED` vs `MISSING`) to prevent activation with uninitialized memory.
- **Real-Time Invisibility Compositor** (`src/compositor.py`):
  - Two discrete operational states: `VISIBLE` (standard webcam feed) and `INVISIBLE` (person pixels replaced with stored background).
  - Keyboard toggle via `I` key (manual control for Stage 4; gesture triggering integrates in Stage 5).
  - **Soft-edge alpha blending**: Gaussian feathering (5px kernel) along the silhouette boundary to prevent jagged pixel aliasing.
  - **Hard binary replacement**: Instant pixel replacement for maximum inference throughput.
  - Safe refusal to activate invisibility when no background is captured, displaying an informative on-screen warning banner.
- **Multi-View Inspection Dashboard (Triptych)**: Simultaneously displays:
  1. **Live Camera Feed**: Webcam video with real-time hand skeleton keypoints and comprehensive HUD.
  2. **Person Binary Mask**: Grayscale mask where the person is white (`255`) and the background is black (`0`).
  3. **Invisibility Composite**: Live composited output showing either normal view or person replaced by background.
- **Dual-Display Architecture**:
  - Native OpenCV high-DPI desktop window (`GestureInvisibility - Stage 4`).
  - Zero-dependency local MJPEG browser stream on `http://localhost:5000` (prevents occluded desktop window issues).
- **Interactive Keyboard Controls**:
  - `B` / `b`: Capture current frame as empty background.
  - `I` / `i`: Toggle invisibility on / off.
  - `V` / `v`: Cycle view modes (`Triptych` -> `Live` -> `Mask` -> `Overlay`).
  - `+` / `-`: Dynamically adjust segmentation confidence threshold in real time (increments of $0.05$).
  - `Q` / `ESC`: Clean exit and hardware release.
- **Automated Test Suite**: 60 comprehensive headless unit tests covering settings validation, FPS smoothing, camera mock failures, hysteresis transitions, mask dimensions, background validation, disk persistence, and soft/hard compositing math.

### Pending Stages (Not Yet Implemented):
- **Stage 5**: Gesture-controlled state management (linking peace sign to invisibility toggle).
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

## The Invisibility Compositing Pipeline

### 1. Mathematical Formulation

When **INVISIBLE** mode is active, pixels classified as belonging to the person must be replaced with the stored empty background:

#### Hard Binary Replacement:
$$\text{Output}(x, y) = \begin{cases} \text{Background}(x, y) & \text{if } \text{Mask}(x, y) = 255 \text{ (Person)} \\ \text{LiveFrame}(x, y) & \text{if } \text{Mask}(x, y) = 0 \text{ (Environment)} \end{cases}$$

#### Soft-Edge Alpha Blending (Feathered):
To eliminate harsh, jagged stair-stepping along curved body contours (hair, arms, clothes), we construct a continuous boundary alpha map:
$$\alpha(x, y) = G_{\sigma} * \left( \frac{\text{Mask}(x, y)}{255.0} \right)$$
$$\text{Output}(x, y) = (1.0 - \alpha(x, y)) \cdot \text{LiveFrame}(x, y) + \alpha(x, y) \cdot \text{Background}(x, y)$$

Where $G_{\sigma}$ is a 2D Gaussian smoothing filter with kernel size $K = 5$.

### 2. Trade-Off Analysis: Feathering vs. Haloing (Ghosting)

- **Hard Binary Boundaries**:
  - *Pros*: Zero blurring overhead; perfectly crisp background reproduction.
  - *Cons*: Jagged pixel aliasing around shoulders and hair; flickering border noise.
- **Gaussian Feathering ($K = 5$)**:
  - *Pros*: Smooth, anti-aliased transitions between live room and stored background.
  - *Cons*: An excessively large kernel (e.g. $K > 15$) causes a semi-transparent border aura or "ghosting" where the background bleeds into the person's silhouette. Our calibrated $5\text{px}$ kernel provides ideal anti-aliasing without visible halos.

### 3. Lighting Shifts & Camera Movement Limitations

Real-world computer-vision invisibility depends on the assumption that the empty background remains static:
1. **Dynamic Lighting**: If sunlight shifts or an overhead lamp is toggled after capturing the background, the reconstructed background region may appear brighter or darker than the surrounding live room. Press `B` to refresh the background.
2. **Camera Shake & Auto-Exposure**: If the webcam is bumped or auto-exposure/white-balance changes, seam artifacts will appear at the mask boundary. Fix webcam exposure in Windows camera settings for best results.
3. **Shadows**: Shadows cast onto walls or desks by the user while sitting down will vanish abruptly during invisibility, which can look slightly unnatural.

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

## Running Stage 4 (Background Capture & Invisibility)

Launch the interactive real-time application:
```powershell
python main.py
```
*(Or run `.\run.bat` or `.\run.ps1`)*

### Workflow for Testing Invisibility:
1. **Launch the application**: Run `python main.py`.
2. **Step out of camera view**: Ensure the camera sees only the empty room/chair.
3. **Capture background**: Press the **`B`** key. You will see a banner: `[CAPTURED] Empty background saved!` and the HUD will update to `BG: CAPTURED (1280x720)`.
4. **Sit back down**: Return to your normal seat in front of the camera.
5. **Toggle Invisibility**: Press the **`I`** key. You will see `INVISIBILITY: ON (INVISIBLE)` and your body will disappear, seamlessly revealing the empty room behind you!
6. **Toggle Back**: Press **`I`** again to return to `INVISIBILITY: OFF (VISIBLE)`.
7. **View in Browser**: Open `http://localhost:5000` in Google Chrome or Microsoft Edge to watch the live feed without window occlusion.

### Interactive Controls
- **`B` / `b`**: Capture current webcam frame as the empty background.
- **`I` / `i`**: Toggle invisibility on / off.
- **`V` / `v`**: Cycle view modes (`TRIPTYCH` -> `LIVE` -> `MASK` -> `OVERLAY`).
- **`+` / `-`**: Adjust segmentation confidence threshold (default `0.50`).
- **`Q` or `ESC`**: Safely exit the application.

---

## Running Automated Tests

All tests run headlessly without physical hardware:
```powershell
pytest -v
```

This runs **60 automated tests** validating:
1. `TestCameraManager`: Camera initialization, FPS smoothing, DirectShow backend, fallback recovery.
2. `TestGestureDetector`: Model downloads, Victory gesture recognition, timestamp tracking, hysteresis smoothing.
3. `TestPersonSegmenter`: Confidence masks, binary thresholding, dimension alignment, triptych composition.
4. `TestBackgroundManager`: Valid capture, empty frame rejection, disk persistence, dimension auto-resizing.
5. `TestInvisibilityCompositor`: Invisibility state guard, live frame passthrough, hard vs. soft compositing, Gaussian feathering gradients.
