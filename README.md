# GestureInvisibility: Gesture-Based Invisibility for Google Meet

**GestureInvisibility** is a real-time computer-vision desktop application built with Python, OpenCV, and Google MediaPipe. The application detects a two-finger peace/Victory gesture (✌️) via your webcam and dynamically removes your body from the video stream—seamlessly revealing the background behind you—before routing the processed video stream to Google Meet using OBS Studio Virtual Camera.

This repository is built incrementally across 8 engineering stages.

---

## Current Status: Stages 1 to 6 Completed

### Implemented Features (Stages 1 through 6):
- **Stage 1 — Webcam Acquisition Engine** (`src/camera.py`): DirectShow-optimized capture on Windows (`cv2.CAP_DSHOW`) with automatic backend fallback, high-precision moving-average smoothed FPS estimation, diagnostic HUD rendering, and guaranteed resource cleanup.
- **Stage 2 — MediaPipe Gesture Recognition** (`src/gesture_detector.py`): Integrates Google MediaPipe's Gesture Recognizer Tasks API running in `VIDEO` mode with monotonic microsecond timestamps. Features dual-hand tracking (`num_hands=2`), geometric hand angle verification, and a dual-threshold hysteresis state machine (`GestureSmoother`) preventing frame-to-frame flicker.
- **Stage 3 — AI Person Segmentation Engine** (`src/person_segmenter.py`): Integrates MediaPipe's `ImageSegmenter` Tasks API with the landscape-optimized Selfie Segmenter model (`selfie_segmenter_landscape.tflite`). Features morphological noise opening (`cv2.MORPH_OPEN`), largest connected-component area filtering, and edge closing to eliminate background speckles.
- **Stage 4 — Background Acquisition & Storage Engine** (`src/background_manager.py` & `src/compositor.py`):
  - Intelligent Auto-Wait empty room capture (`B` key): monitors pixel occupancy and snaps only when you step completely out of frame, confirmed by an audio beep.
  - Disk persistence (`data/captured_background.jpg`) so empty rooms can be reused across application launches.
  - One-click deletion & reset (`C` key).
  - Soft-edge Gaussian boundary feathering ($K = 5\text{px}$) preventing stair-stepping aliasing without haloing.
- **Stage 5 — Peace-Sign-Controlled Invisibility** (`src/invisibility_controller.py`):
  - Dedicated state machine decoupling probabilistic perception from visual output.
  - **Hold-to-Disappear Interaction**: Showing a clear Victory/peace sign causes the user's body to disappear instantly; lowering the hand restores visibility.
  - **Temporal Release Grace Period**: Configurable grace frames (default: 2 frames) hold invisibility during momentary hand dropouts or rapid gestures.
  - **Fail-Safe Background Guard**: If no background is captured, the application safely remains in `VISIBLE` mode with a `BLOCKED (CAPTURE BG FIRST)` guidance notice.
  - **Manual Lock Fallback** (`I` key): Allows toggling invisibility lock on/off for debugging or holding invisibility without keeping a hand raised.
  - **Audio Feedback**: System audio chimes signal when entering invisibility ($1600\text{Hz}$) and returning to visibility ($900\text{Hz}$).
- **Stage 6 — OBS Virtual Camera & Google Meet Integration**:
  - Dedicated preview output window titled **`GestureInvisibility Output`** designed specifically for OBS Studio Window Capture.
  - **Clean Output Mode** (`--clean-output` or `D` key): Instantly hides diagnostic HUD text, bounding boxes, and skeletons, outputting pristine, meeting-ready 1280x720 16:9 video.
  - **Single Full-Screen View** (`--view composite` or `V` key): Displays only the final composited video rather than intermediate masks or skeletons.
- **Dual-Display Architecture**:
  - Native OpenCV desktop window (`GestureInvisibility Output`).
  - Zero-dependency local MJPEG web browser dashboard (`http://localhost:5000`) with real-time status pills, thumbnail preview, and remote control toolbar.
- **Automated Test Suite**: **82 comprehensive headless unit tests** covering settings, camera, gestures, segmentation, background validation, compositing, state transitions, and OBS configuration.

---

## Architecture: Pipeline & OBS Integration

The complete end-to-end video flow is cleanly decoupled across three distinct subsystems:

```
[ Physical Webcam ]
         │ (1280x720 @ 30 FPS)
         ▼
[ GestureInvisibility (Python) ]
  ├── 1. GestureDetector: MediaPipe Hand Landmarks + Victory Recognition
  ├── 2. PersonSegmenter: MediaPipe Selfie Segmenter (Per-Pixel Mask)
  ├── 3. InvisibilityController: Gesture State Machine + Hysteresis + Grace
  └── 4. InvisibilityCompositor: Alpha-Feathered Pixel Replacement
         │
         ▼
[ Dedicated Window: "GestureInvisibility Output" ]
         │ (Native Window Capture / BitBlt)
         ▼
[ OBS Studio ]
  └── Scene: Window Capture -> OBS Virtual Camera
         │
         ▼
[ Google Meet ]
  └── Settings -> Video -> Camera: "OBS Virtual Camera"
```

### Separation of Responsibilities:
1. **Python Application**: Owns webcam acquisition, AI gesture tracking, person segmentation, background replacement, and window rendering.
2. **OBS Studio**: Owns window capture, scaling/framing, and virtual camera broadcasting.
3. **Google Meet**: Owns selecting the virtual camera as its video input.

---

## Models & Provenance

Both AI models run locally on CPU with zero cloud transmission:

| Model | Purpose | Official Source URL | Local File | Size |
| :--- | :--- | :--- | :--- | :--- |
| **Gesture Recognizer** | 21 3D Hand Landmarks & Victory Gesture | [Google Cloud Storage](https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task) | `models/gesture_recognizer.task` | ~8.37 MB |
| **Selfie Segmenter (Landscape)** | Per-Pixel Person Segmentation | [Google Cloud Storage](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite) | `models/selfie_segmenter_landscape.tflite` | ~250 KB |

*Note: The application automatically verifies local model files on startup and downloads them from the official Google URLs if missing.*

---

## Mathematical Formulation: Invisibility Compositing

When **INVISIBLE** mode is triggered by the peace sign, pixels classified as person are replaced by the stored empty background:

### Soft-Edge Alpha Blending (Feathered):
To eliminate harsh, jagged stair-stepping along curved body contours (hair, arms, clothes), a continuous boundary alpha map is constructed:
$$\alpha(x, y) = G_{\sigma} * \left( \frac{\text{Mask}(x, y)}{255.0} \right)$$
$$\text{Output}(x, y) = (1.0 - \alpha(x, y)) \cdot \text{LiveFrame}(x, y) + \alpha(x, y) \cdot \text{Background}(x, y)$$

Where $G_{\sigma}$ is a 2D Gaussian smoothing filter with kernel size $K = 5\text{px}$.

---

## Windows Setup & Installation

### 1. Open PowerShell or Command Prompt
Navigate to the project root directory:
```powershell
cd c:\Harini\Disappear_Meet
```

### 2. Activate the Virtual Environment
```powershell
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell displays an execution policy error, run: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`)*

### 3. Install Dependencies
```powershell
python -m pip install -r requirements.txt
```

---

## Running Stage 5 (Peace-Sign-Controlled Invisibility)

Launch the interactive application:
```powershell
python main.py
```

### Step-by-Step Testing Workflow:
1. **Launch the application**: Run `python main.py`.
2. **Capture the empty room**:
   - Press **`B`** (or click **`📸 Recapture Empty Room`** on `http://localhost:5000`).
   - Step completely out of view of the webcam.
   - The AI will verify the room is empty, emit an audio **BEEP**, and save `data/captured_background.jpg`.
3. **Sit back down**: Return to your normal seat in front of the camera.
4. **Show Peace Sign (✌️)**:
   - Hold up a two-finger Victory / peace sign.
   - You will hear a confirmation chime ($1600\text{Hz}$) and your body will vanish, revealing the empty background behind you!
5. **Lower your hand**:
   - Lower your hand back down.
   - You will hear a return chime ($900\text{Hz}$) and cleanly reappear.
6. **Manual Fallback**:
   - Press **`I`** to lock invisibility ON without having to hold your hand raised.
   - Press **`I`** again to return to peace-sign gesture control.

---

## Running Stage 6 (OBS Studio & Google Meet Integration)

To stream into OBS and Google Meet with pure, meeting-ready video (no diagnostic text, no skeletons):
```powershell
python main.py --view composite --clean-output
```
*(Tip: You can also start normally with `python main.py` and press **`V`** to switch to composite view and **`D`** to toggle HUD overlays on/off!)*

---

### Step-by-Step OBS Studio Setup Guide

#### Step 1: Install OBS Studio
If you do not have OBS Studio installed:
1. Download OBS Studio for Windows from the official website: **[https://obsproject.com/](https://obsproject.com/)**.
2. Run the installer and launch OBS Studio.

#### Step 2: Launch GestureInvisibility
Open PowerShell and start GestureInvisibility in Clean OBS Mode:
```powershell
python main.py --view composite --clean-output
```
Keep this window open on your screen (do not minimize it, though it can be behind other windows).

#### Step 3: Create a Dedicated Scene in OBS
1. In OBS Studio, look at the **Scenes** dock in the bottom-left corner.
2. Click the **`+`** button, name the scene `GestureInvisibility Scene`, and click **OK**.

#### Step 4: Add the Window Capture Source
1. In the **Sources** dock (next to Scenes), click the **`+`** button.
2. Select **`Window Capture`**.
3. Name the source `GestureInvisibility Window` and click **OK**.
4. In the properties dialog:
   - **Window**: Select `[python.exe]: GestureInvisibility Output` (or `[GestureInvisibility Output]`).
   - **Capture Method**: Select `Windows 10 (1903 and up)` (recommended on Windows 10/11) or `BitBlt`.
   - **Window Match Priority**: Select `Window title must match`.
   - **Capture Cursor**: Uncheck this box so your mouse cursor does not appear on your meeting feed.
5. Click **OK**.

#### Step 5: Adjust Framing in OBS
- Right-click the newly added video source in the preview canvas.
- Navigate to **Transform** → **Fit to screen** (or press `Ctrl + F`).
- Verify that OBS now displays your live webcam feed at 1280x720.

#### Step 6: Start OBS Virtual Camera
1. In the bottom-right dock of OBS Studio (**Controls** dock), click **`Start Virtual Camera`**.
2. The button will change to `Stop Virtual Camera`, indicating that the virtual camera driver is actively broadcasting.

---

### Step-by-Step Google Meet Setup Guide

#### Step 1: Open Google Meet
1. Open Google Chrome or Microsoft Edge.
2. Go to **[https://meet.google.com/](https://meet.google.com/)** and click **New meeting** → **Start an instant meeting** (or join a scheduled meeting).

#### Step 2: Select OBS Virtual Camera
1. In Google Meet, click the **Three Dots (More options)** at the bottom of the screen → **Settings**.
2. In the Settings modal, click on the **Video** tab on the left.
3. Under **Camera**, click the dropdown and select **`OBS Virtual Camera`**.
4. Set **Send resolution (maximum)** to **High definition (720p)**.

#### Step 3: Verify the Effect in Meeting Preview
1. Look at your video tile in Google Meet.
2. You will see your live webcam feed arriving via OBS.
3. Hold up your **Peace Sign (✌️)**:
   - Your body will disappear in the Google Meet video tile, showing only your empty chair and room!
4. Lower your hand:
   - Your body cleanly reappears!

> [!NOTE]
> If Google Meet displays a black screen when selecting OBS Virtual Camera, make sure you clicked **`Start Virtual Camera`** in OBS Studio and that the source in OBS is active.

---

## Interactive Controls Reference

| Key | Web Button | Description |
| :---: | :---: | :--- |
| **`B`** | `📸 Recapture Empty Room` | Triggers intelligent auto-wait capture of the empty room. |
| **`C`** | `🗑️ Delete Background & Reset` | Permanently deletes saved background and resets state. |
| **`I`** | `👁️ Force Invisibility Toggle` | Manually locks invisibility ON/OFF (fallback override). |
| **`D`** | `🧹 Toggle Clean Video` | Toggles Clean OBS Mode (hides/shows HUD diagnostics). |
| **`V`** | `🖥️ Switch View` | Cycles visualization (`Triptych` ⇄ `Composite` ⇄ `Live` ⇄ `Mask` ⇄ `Overlay`). |
| **`+` / `-`** | N/A | Increments/decrements person segmentation confidence threshold ($0.05$). |
| **`Q` / `ESC`** | N/A | Safely stops pipeline, releases camera hardware, and exits. |

---

## Running Automated Tests

All tests run headlessly without physical webcam hardware, OBS, or display:
```powershell
pytest -v
```

This runs **82 automated unit tests** validating:
1. `tests/test_camera.py`: Camera capture, DirectShow backend, fallback recovery, smoothed FPS counter, HUD rendering.
2. `tests/test_gesture_detector.py`: Model downloads, 21 landmark tracking, palm vectors, geometric peace sign validation, hysteresis smoothing.
3. `tests/test_person_segmenter.py`: Model verification, binary thresholding, dimension alignment, morphological noise filtering, triptych composition.
4. `tests/test_compositor.py`: BackgroundManager validation, disk persistence, dynamic resizing, soft-edge alpha blending, Gaussian boundary feathering.
5. `tests/test_invisibility_controller.py`: InvisibilityController state machine, peace sign activation, release grace periods, missing background safety guards, manual toggle lock.
6. `tests/test_stage6_obs.py`: Stable window title validation, clean output flag parsing, 16:9 aspect ratio enforcement.
7. `tests/test_settings.py`: Immutability, range validation, environment variable overrides.
