# GestureInvisibility: Gesture-Controlled Invisibility for Google Meet

**GestureInvisibility** is a real-time computer-vision and deep-learning desktop application built with Python, OpenCV, and Google MediaPipe. The application detects a two-finger Peace / Victory gesture (✌️) via your webcam and dynamically removes your visible body from the video stream—revealing the empty room behind you—before routing the processed video stream to Google Meet using OBS Studio Virtual Camera.

---

## 1. Problem Statement
In video conferencing (Google Meet, Zoom, Microsoft Teams), participants frequently need to step away from their desk, protect their privacy, or create engaging visual presentations. Existing solutions rely on generic background blur or artificial virtual backgrounds that merely paste an image *behind* the user. There is no intuitive, gesture-driven mechanism allowing a user to vanish on command without physically touching their computer keyboard or mouse.

## 2. Project Objectives
1. **Zero-Touch Gesture Control**: Trigger disappearance seamlessly by presenting a natural two-finger Victory / peace sign (✌️), and reappear instantly when lowering the hand.
2. **AI-Driven Body Segmentation**: Segment the user's silhouette at the pixel level in real time without requiring a green screen (chroma key).
3. **Artifact-Free Invisibility Compositing**: Dynamically substitute person pixels with a stored empty room background using Gaussian boundary feathering.
4. **Broadcast Integration**: Stream the processed output into Google Meet using OBS Studio Virtual Camera as a universal DirectShow device.
5. **Local & Private Execution**: Run all deep-learning inferences locally on the CPU with zero cloud transmission or privacy exposure.

---

## 3. How the Invisibility Effect Works
The invisibility effect operates on the principle of **temporal background subtraction and alpha-blended reconstruction**:

1. **Empty Background Acquisition**: Before the call, the user steps out of frame. The system verifies that the room is empty and captures a baseline image of the environment ($B$).
2. **Real-Time Person Perception**: As the user sits down, the MediaPipe Selfie Segmenter generates a per-pixel probability mask identifying human pixels ($M$).
3. **Gesture State Machine**: The MediaPipe Gesture Recognizer detects 21 3D hand landmarks. When index and middle fingers are extended while ring and pinky fingers are curled (Victory sign), the state machine confirms the gesture.
4. **Soft-Edge Alpha Compositing**: When invisibility is active, the output pixel $O(x, y)$ is computed as:
   $$\alpha(x, y) = G_{\sigma} * \left( \frac{M(x, y)}{255.0} \right)$$
   $$O(x, y) = (1.0 - \alpha(x, y)) \cdot I_{\text{live}}(x, y) + \alpha(x, y) \cdot B(x, y)$$
   Where $G_{\sigma}$ is a 2D Gaussian smoothing filter ($K = 5\text{px}$) preventing jagged stair-stepping edges while ensuring $100\%$ background replacement inside the person's silhouette.

---

## 4. Technologies Used and Purpose
| Technology | Version | Purpose in Project |
| :--- | :--- | :--- |
| **Python** | 3.11.9 (64-bit) | Primary programming language and pipeline orchestration. |
| **OpenCV (`opencv-python`)** | >= 4.8.0 | Hardware camera acquisition (DirectShow), color space conversion, Gaussian feathering, morphological filtering, and high-DPI desktop display. |
| **Google MediaPipe Tasks** | >= 0.10.14 | Real-time on-device AI inference: Hand landmark tracking, Victory gesture recognition, and Selfie person segmentation. |
| **NumPy** | >= 1.24.0 | High-performance vectorized matrix manipulation and image array slicing. |
| **OBS Studio** | Latest (30.x+) | Captures dedicated preview window via Windows Graphics Capture and broadcasts through DirectShow Virtual Camera. |
| **Google Meet** | Web (Chrome/Edge)| Target video conferencing platform ingesting the OBS Virtual Camera. |
| **Pytest** | >= 8.0.0 | Headless automated unit and integration testing suite (87 tests). |

---

## 5. System Architecture and Data Flow

```
                      ┌──────────────────────────────────────────────┐
                      │            Physical Webcam Stream            │
                      └──────────────────────┬───────────────────────┘
                                             │ (DirectShow: 1280x720 @ 30 FPS)
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │           CameraManager (camera.py)          │
                      └──────────────────────┬───────────────────────┘
                                             │
                      ┌──────────────────────┴───────────────────────┐
                      │                                              │
                      ▼                                              ▼
┌───────────────────────────────────────────┐  ┌───────────────────────────────────────────┐
│     GestureDetector (gesture_detector.py) │  │    PersonSegmenter (person_segmenter.py)  │
│  - 21 3D Hand Landmarks                   │  │  - Selfie Segmenter (Landscape TFLite)    │
│  - Geometric Angle Verification           │  │  - Morphological Noise Filtering          │
│  - Dual-Threshold Hysteresis Smoother     │  │  - High-Contrast Binary Person Mask       │
└─────────────────────┬─────────────────────┘  └─────────────────────┬─────────────────────┘
                      │                                              │
                      └──────────────────────┬───────────────────────┘
                                             │
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │ InvisibilityController (invisibility_ctrl.py)│
                      │  - Hold-to-Disappear State Machine           │
                      │  - Temporal Grace Frames (Anti-Dropout)      │
                      │  - Fail-Safe Missing Background Guard        │
                      └──────────────────────┬───────────────────────┘
                                             │
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │    InvisibilityCompositor (compositor.py)    │
                      │  - Soft-Edge Gaussian Alpha Blending (K=5px) │
                      │  - Stored Background Replacement             │
                      └──────────────────────┬───────────────────────┘
                                             │
                      ┌──────────────────────┴───────────────────────┐
                      │                                              │
                      ▼                                              ▼
┌───────────────────────────────────────────┐  ┌───────────────────────────────────────────┐
│      Native Desktop Preview Window        │  │       Local MJPEG Web Dashboard           │
│        "GestureInvisibility Output"       │  │          http://localhost:5000            │
└─────────────────────┬─────────────────────┘  └───────────────────────────────────────────┘
                      │ (Windows Graphics Capture / BitBlt)
                      ▼
┌───────────────────────────────────────────┐
│        OBS Studio (Window Capture)        │
│  - Transformation: Fit to Screen (16:9)   │
│  - Broadcast: Start Virtual Camera        │
└─────────────────────┬─────────────────────┘
                      │ (DirectShow Virtual Device)
                      ▼
┌───────────────────────────────────────────┐
│      Google Meet (Web Video Call)         │
│  - Settings -> Video -> OBS Virtual Camera│
└───────────────────────────────────────────┘
```

---

## 6. Project Folder Structure
```
c:\Harini\Disappear_Meet\
├── config/
│   ├── __init__.py
│   └── settings.py              # Centralized immutable CameraSettings configuration
├── data/
│   └── captured_background.jpg  # Locally persisted empty room background image
├── models/
│   ├── gesture_recognizer.task  # MediaPipe Gesture Recognizer bundle (~8.37 MB)
│   └── selfie_segmenter_landscape.tflite # MediaPipe Selfie Segmenter model (~250 KB)
├── src/
│   ├── __init__.py              # Module exports
│   ├── background_manager.py    # Background capture, validation, and disk persistence
│   ├── camera.py                # DirectShow webcam capture, FPS counter, HUD rendering
│   ├── compositor.py            # Alpha-feathered pixel compositing engine
│   ├── gesture_detector.py      # MediaPipe gesture recognition & geometric validation
│   ├── invisibility_controller.py # Finite state machine with hysteresis and grace periods
│   ├── person_segmenter.py      # MediaPipe selfie segmentation & morphological filtering
│   └── web_streamer.py          # Local browser streaming server & interactive GUI toolbar
├── tests/
│   ├── __init__.py
│   ├── test_camera.py           # Camera acquisition & FPS counter tests
│   ├── test_compositor.py       # BackgroundManager & Compositor unit tests
│   ├── test_gesture_detector.py # GestureSmoother & geometric validator tests
│   ├── test_invisibility_controller.py # State machine & grace frame tests
│   ├── test_person_segmenter.py # Person segmentation & noise filter tests
│   ├── test_settings.py         # Configuration validation tests
│   ├── test_stage6_obs.py       # OBS window title & clean output tests
│   └── test_stage7_integration.py # End-to-end integration & teardown tests
├── .gitignore                   # Ignores bytecode, caches, model binaries, and captured images
├── DEMO_CHECKLIST.md            # Step-by-step demonstration sequence & backup plan
├── main.py                      # Main application pipeline entry point & CLI parser
├── PROJECT_REPORT.md            # Academic project report for undergraduate evaluation
├── requirements.txt             # Minimal verified Python dependencies
├── run.bat                      # Windows Command Prompt launcher
├── run.ps1                      # Windows PowerShell launcher
├── test_preview.py              # Quick 10-second hardware webcam diagnostic script
└── USER_GUIDE.md                # Non-technical step-by-step user manual
```

---

## 7. Supported Operating System & Python Version
- **Operating System**: Windows 10 / Windows 11 (64-bit).
- **Python Version**: Python 3.11.x (tested on Python 3.11.9 64-bit).

---

## 8. Installation Instructions

### Step 1: Open PowerShell
```powershell
cd c:\Harini\Disappear_Meet
```

### Step 2: Activate the Virtual Environment
```powershell
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell displays an execution policy warning, run: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`)*

### Step 3: Install Required Packages
```powershell
python -m pip install -r requirements.txt
```

---

## 9. Model Download and Setup
Both models run locally on CPU without GPU or cloud requirements. If missing, the application automatically verifies local checksums and downloads them from official Google Cloud endpoints:

1. **Gesture Recognizer**: `models/gesture_recognizer.task` (~8.37 MB)  
   *Source*: `https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task`
2. **Selfie Segmenter**: `models/selfie_segmenter_landscape.tflite` (~250 KB)  
   *Source*: `https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite`

---

## 10. Exact Commands to Run the Application

### A. Recommended for OBS & Google Meet (Clean 1080p/720p Video)
```powershell
python main.py --view composite --clean-output
```
*(Starts the output window in single-screen mode with diagnostic HUD text suppressed, ideal for meeting feeds).*

### B. Interactive Multi-Panel Inspection (Triptych Dashboard)
```powershell
python main.py
```
*(Simultaneously shows: 1. Live Feed with Skeleton, 2. Binary Mask, 3. Invisibility Composite).*

### C. Convenient Launchers
- In PowerShell: `.\run.ps1`
- In Command Prompt: `run.bat`

---

## 11. How to Capture the Empty Background
1. Start the application.
2. Step out of the camera's field of view so only your empty chair and room are visible.
3. Press **`B`** on your keyboard (or click **`📸 Recapture Empty Room`** on `http://localhost:5000`).
4. The auto-wait system verifies that no person is in the frame, emits an audio **BEEP!**, and saves `data/captured_background.jpg`.
5. Sit back down. The background is now calibrated.

---

## 12. How to Activate and Deactivate Invisibility
- **Activate**: Hold up a clear **Peace / Victory Sign (✌️)** with your index and middle fingers. The system confirms the gesture in $\approx 100\text{ms}$, plays an audio chime ($1600\text{Hz}$), and your body vanishes!
- **Maintain**: Keep your hand raised or hold the gesture. Invisibility remains steadily active without flickering.
- **Deactivate**: Lower your hand. After a 2-frame grace period ($\approx 160\text{ms}$), you hear a return chime ($900\text{Hz}$) and cleanly reappear!
- **Manual Lock (Fallback)**: Press **`I`** to lock invisibility ON without having to keep your hand up. Press **`I`** again to return to peace-sign gesture control.

---

## 13. Interactive Keyboard Controls

| Key | Action | Purpose |
| :---: | :--- | :--- |
| **`B`** | Capture Background | Initiates intelligent auto-wait empty room capture. |
| **`C`** | Reset Background | Permanently deletes saved background frame and resets state. |
| **`I`** | Manual Invisibility | Manually toggles invisibility ON/OFF (debugging override). |
| **`D`** | Toggle Clean Mode | Shows or hides diagnostic HUD overlays (OBS Broadcast Mode). |
| **`V`** | Switch View Mode | Cycles between `Triptych` ⇄ `Composite` ⇄ `Live` ⇄ `Mask` ⇄ `Overlay`. |
| **`+` / `-`**| Adjust Threshold | Increments/decrements segmentation confidence cutoff by $0.05$. |
| **`Q` / `ESC`** | Clean Exit | Safely stops pipeline, releases webcam, and closes all windows. |

---

## 14. OBS Studio Setup Guide
1. Download and install **OBS Studio** from [https://obsproject.com/](https://obsproject.com/).
2. Launch GestureInvisibility: `python main.py --view composite --clean-output`.
3. In OBS Studio under **Scenes**, click **`+`** and create `GestureInvisibility Scene`.
4. Under **Sources**, click **`+`** → **`Window Capture`**. Name it `GestureInvisibility Window`.
5. In properties:
   - **Window**: Select `[python.exe]: GestureInvisibility Output`.
   - **Capture Method**: Select `Windows 10 (1903 and up)` (or `BitBlt`).
   - **Capture Cursor**: Uncheck this box.
6. Right-click the video canvas → **Transform** → **Fit to screen** (`Ctrl + F`).
7. In the bottom-right **Controls** dock, click **`Start Virtual Camera`**.

---

## 15. Google Meet Setup Guide
1. Open Google Chrome or Microsoft Edge and navigate to **[https://meet.google.com/](https://meet.google.com/)**.
2. Click **New meeting** → **Start an instant meeting**.
3. Click the **Three Dots (More options)** at the bottom → **Settings** → **Video**.
4. In the **Camera** dropdown, select **`OBS Virtual Camera`**.
5. Set **Send resolution (maximum)** to **High definition (720p)**.
6. Verify your self-view in Google Meet. Raise your peace sign to vanish before your colleagues!

---

## 16. Troubleshooting Guide
- **Webcam Access Denied / Black Screen**: Ensure no other application (Zoom, Teams, Discord, Skype) is currently using your webcam. Windows allows only one application to open the camera at a time.
- **Background Shows Person's Face/Hair (Ghosting)**: You were sitting in front of the camera when the background was captured. Press **`C`** to delete it, step out of view, and press **`B`** to recapture an empty room.
- **Invisibility Blocked Notice**: The HUD displays `BLOCKED (CAPTURE BG FIRST)`. Step aside and press **`B`** to capture a background before trying to disappear.
- **OBS Window Capture Shows Black Box**: In OBS Window Capture properties, change **Capture Method** from *Automatic* to **Windows 10 (1903 and up)**. Ensure `GestureInvisibility Output` is not minimized to the Windows taskbar.
- **Google Meet Does Not Show OBS Virtual Camera**: In OBS Studio, ensure you clicked **`Start Virtual Camera`** in the bottom-right dock. Refresh your browser tab.

---

## 17. Known Limitations
1. **Static Background Dependency**: The system assumes the room background remains stationary. If sunlight changes significantly or overhead lamps are toggled, press **`B`** to refresh the background.
2. **Dynamic Shadows**: Shadows cast onto background walls by the user while sitting down will vanish abruptly during invisibility.
3. **Window Minimization**: Minimizing the OpenCV desktop window causes Windows OS to pause its rendering loop. Keep the window open (it can be placed behind OBS or your browser).

---

## 18. Test Results & Reproducibility
The project includes a comprehensive headless test suite requiring zero physical hardware:
```powershell
pytest -v
```
**Results**: **87 passed in 13.75s (100% pass rate)**.
- `test_camera.py`: 10 tests (DirectShow fallback, FPS smoothing, resource cleanup).
- `test_gesture_detector.py`: 20 tests (MediaPipe inference, geometric victory validator, hysteresis streaks).
- `test_person_segmenter.py`: 12 tests (Selfie Segmenter inference, binary masks, noise filter).
- `test_compositor.py`: 15 tests (BackgroundManager validation, soft-edge alpha feathering, disk persistence).
- `test_invisibility_controller.py`: 9 tests (State machine, grace periods, missing background guards).
- `test_stage6_obs.py`: 5 tests (Window titles, clean output flag, 16:9 aspect ratio).
- `test_stage7_integration.py`: 5 tests (End-to-end integration, error recovery, non-target gesture rejection).
- `test_settings.py`: 11 tests (Immutability, boundary constraints, environment overrides).

---

## 19. Future Enhancements
1. **Dynamic Lighting Adaptation**: Continuously update ambient background lighting using running Gaussian mixture models ($W \times H \times K$).
2. **Virtual Background Presets**: Allow loading synthetic digital backgrounds (office, library, beach) when the physical room cannot be captured empty.
3. **Multi-Gesture Control Palette**: Support additional gestures (e.g. Open Palm to mute microphone, Thumbs Up to react).
4. **Native DirectShow Virtual Camera Filter**: Bundle a lightweight virtual camera DLL directly in Python to bypass OBS Studio for streamlined one-click setups.
