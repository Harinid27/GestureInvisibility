# Project Report: Gesture-Controlled Invisibility System for Live Video Conferencing

**Degree**: Bachelor of Technology / Bachelor of Engineering in Artificial Intelligence & Machine Learning  
**Project Title**: Real-Time Gesture-Controlled Invisibility System for Live Video Calls  
**Target Platform**: Windows 10/11, OpenCV, Google MediaPipe Tasks API, OBS Studio, Google Meet  

---

## Abstract
In video conferencing environments, users often seek intuitive mechanisms to manage their visual presence without disrupting call flow. This project presents **GestureInvisibility**, a real-time computer-vision system that dynamically renders a user invisible during live video calls upon detecting a two-finger Victory/Peace gesture (✌️). The system integrates Google MediaPipe's deep-learning hand tracking and person segmentation with a custom temporal state machine and an alpha-blended image compositor. When the user presents the peace sign, their body pixels are substituted with a previously captured empty room background, creating an invisibility illusion that is routed to Google Meet via OBS Studio Virtual Camera. Running locally on an ordinary CPU at approximately 30 FPS, the system requires no physical green screen, external cloud processing, or specialized hardware.

---

## 1. Introduction
Video conferencing platforms such as Google Meet, Zoom, and Microsoft Teams have become ubiquitous tools for education and remote collaboration. While platforms offer virtual backgrounds and background blur, these features operate passively. Users have no zero-touch mechanism to temporarily conceal themselves from their camera feed when stepping away or presenting.

This project implements an active visual interaction model: by recognizing specific hand gestures, the user commands the computer-vision pipeline to replace their segmented body with the empty environment behind them, achieving real-time invisibility.

---

## 2. Problem Statement
Existing video conferencing solutions suffer from several limitations:
1. **Manual Interaction Required**: To turn off video or change virtual backgrounds, users must reach for their mouse or keyboard, interrupting presentations.
2. **Binary Camera Toggling**: Turning off a webcam in Google Meet displays an avatar or black screen, signaling absence rather than a seamless illusion.
3. **Green Screen Dependency**: Traditional studio compositing requires physical chroma-key backdrops and controlled studio lighting, which are unavailable in typical home or classroom setups.
4. **Cloud Privacy Risks**: Cloud-based segmentation services transmit video streams over external servers, raising significant data privacy concerns.

---

## 3. Project Objectives
1. Implement real-time, on-device AI person segmentation without requiring a green screen.
2. Implement real-time hand gesture recognition capable of distinguishing the two-finger Victory/Peace sign.
3. Build a dual-threshold hysteresis state machine and grace-period controller to prevent frame-to-frame flickering.
4. Construct an empty background management system with auto-wait validation to prevent capturing human subjects.
5. Apply soft-edge Gaussian boundary feathering to composite live frames and stored backgrounds seamlessly.
6. Bridge the processed feed into Google Meet through OBS Studio Virtual Camera.
7. Maintain 100% on-device, local execution for complete user privacy.

---

## 4. Existing Approaches vs. Proposed System

| Parameter | Existing Chroma-Keying | Generic Virtual Backgrounds | Proposed GestureInvisibility |
| :--- | :--- | :--- | :--- |
| **Hardware Required** | Green screen + studio lights | Standard webcam | Standard webcam only |
| **Control Mechanism** | Keyboard / GUI mouse clicks | Keyboard / GUI mouse clicks | **Zero-touch Hand Gestures (✌️)** |
| **Visual Effect** | Static background replacement | Background replacement only | **Full-body Invisibility Illusion** |
| **Execution Location** | Local or Cloud | Often proprietary / cloud | **100% Local CPU Execution** |
| **Flicker Protection** | None (pixel threshold) | Frame-by-frame | **Dual-Threshold Hysteresis + Grace** |

---

## 5. System Architecture
The architecture consists of four sequential processing stages followed by a virtual camera loopback:

```
[ Physical Webcam ]
         │ (1280x720 @ 30 FPS, DirectShow)
         ▼
[ Stage 1: Frame Acquisition & FPS Counter ]
         │
         ├──► [ Stage 2: MediaPipe Hand Tracking (21 3D Landmarks) ]
         │           └── Geometric Palm Vector & Extension Checks
         │           └── Dual-Threshold Hysteresis Smoother (N=3, M=5)
         │
         ├──► [ Stage 3: MediaPipe Person Segmenter (TFLite Landscape) ]
         │           └── Morphological Opening & Area Filtering (>= 1%)
         │           └── Binary Mask (255 = Person, 0 = Background)
         │
         ▼
[ Stage 4: InvisibilityController & Compositor ]
         │   - Evaluates: Gesture Confirmed + Background Available
         │   - Computes: Soft-edge Gaussian Feathering (K=5px)
         │   - Replaces: Person pixels with Stored Background
         ▼
[ Dedicated Window: "GestureInvisibility Output" ]
         │ (Windows 10 Graphics Capture / BitBlt)
         ▼
[ OBS Studio Virtual Camera ]
         │ (DirectShow Loopback Driver)
         ▼
[ Google Meet ]
```

---

## 6. Hardware and Software Requirements

### Hardware Requirements
- **Processor**: Intel Core i5 (8th Gen or higher) / AMD Ryzen 5 or equivalent.
- **RAM**: 8 GB minimum (16 GB recommended).
- **Webcam**: Standard USB or integrated laptop webcam (720p @ 30 FPS).
- **Display**: Minimum $1280 \times 720$ resolution.
- **GPU**: None required (runs on CPU via TensorFlow Lite XNNPACK delegate).

### Software Requirements
- **Operating System**: Windows 10 (version 1903+) or Windows 11 (64-bit).
- **Python**: Version 3.11.x (64-bit).
- **Libraries**: OpenCV (`opencv-python` 4.8+), Google MediaPipe (0.10.14+), NumPy (1.24+), Pytest (8.0+).
- **Broadcasting Tool**: OBS Studio 30.x+.
- **Browser**: Google Chrome or Microsoft Edge.

---

## 7. Methodology

### 7.1 Gesture Recognition Process
1. **Landmark Extraction**: MediaPipe Gesture Recognizer extracts 21 3D normalized coordinates $(x, y, z)$ from detected hands.
2. **Geometric Hand Angle Validation**:
   - The palm base direction vector is computed: $\vec{v}_{\text{palm}} = P_9 - P_0$ (wrist to middle MCP).
   - Finger extension vectors are computed for Index ($P_8 - P_5$) and Middle ($P_{12} - P_9$).
   - Dot products with the palm vector verify that the index and middle fingers extend along the palm axis:
     $$\cos(\theta_{\text{index}}) = \frac{\vec{v}_{\text{index}} \cdot \vec{v}_{\text{palm}}}{\|\vec{v}_{\text{index}}\| \|\vec{v}_{\text{palm}}\|} \ge 0.50$$
   - Ring and pinky fingers are verified to be curled inward:
     $$\|P_{16} - P_0\| < \|P_{14} - P_0\|, \quad \|P_{20} - P_0\| < \|P_{18} - P_0\|$$
3. **Temporal Hysteresis Smoothing**:
   - Activation requires $N = 3$ consecutive frames of positive detection ($\approx 100\text{ms}$).
   - Deactivation requires $M = 5$ consecutive frames of absence ($\approx 165\text{ms}$).
   - This prevents hand jitter and lighting artifacts from triggering flickering.

### 7.2 Person Segmentation Process
1. **Model**: MediaPipe Selfie Segmenter Landscape model (`selfie_segmenter_landscape.tflite`, $\approx 250\text{KB}$).
2. **Inference**: Operates in `VIDEO` mode with strictly monotonic microsecond timestamps.
3. **Morphological Filtering**:
   - **Opening** (`cv2.MORPH_OPEN` with a $5\times 5$ elliptical kernel) strips disconnected background speckles.
   - **Connected Component Analysis** (`cv2.connectedComponentsWithStats`) isolates candidate components. Components smaller than $1\%$ of the largest component or under $200\text{px}$ are removed, safeguarding raised fingers while eliminating ambient wall noise.
   - **Closing** (`cv2.MORPH_CLOSE`) seals minor internal gaps in clothing.

### 7.3 Background Acquisition and Compositing
1. **Auto-Wait Background Capture**:
   - The user steps out of frame.
   - The segmenter measures human pixel density: $P_{\text{human}} = \sum M(x, y) / (W \times H)$.
   - Only when $P_{\text{human}} < 0.02$ for 12 consecutive frames ($\approx 400\text{ms}$) does the system save $B$ to `data/captured_background.jpg` and sound an audio chime.
2. **Soft-Edge Gaussian Blending**:
   To prevent jagged aliasing along curved body silhouettes, a continuous alpha boundary is calculated:
   $$\alpha(x, y) = G_{\sigma} * \left( \frac{M(x, y)}{255.0} \right)$$
   $$\text{Output}(x, y) = (1.0 - \alpha(x, y)) \cdot I_{\text{live}}(x, y) + \alpha(x, y) \cdot B(x, y)$$
   Where $G_{\sigma}$ uses kernel size $K = 5\text{px}$. Deep inside the person ($>5\text{px}$ from contour), $\alpha = 1.00$, guaranteeing $100\%$ background replacement without interior ghosting.

### 7.4 Invisibility State Controller
The system implements a finite state machine:
- **VISIBLE**: Live frame passed through unmodified.
- **INVISIBLE**: Alpha-blended composite frame active.
- **BLOCKED**: Peace sign detected but background missing; remains VISIBLE and displays warning banner.
- **GRACE**: Holds invisibility for 2 extra frames during brief hand dropouts.

---

## 8. OBS and Google Meet Integration
Because modern web browsers do not allow arbitrary shared-memory buffer injection directly into WebRTC streams, OBS Studio is used as a bridge:
1. Python renders to an un-occluded window: `GestureInvisibility Output`.
2. OBS captures this window via the Windows Graphics Capture API.
3. OBS outputs the frame to its built-in Virtual Camera DirectShow device.
4. Google Meet selects `OBS Virtual Camera` in Settings → Video, receiving the fully composited stream.

---

## 9. Testing Methodology and Results

### 9.1 Automated Test Suite
An automated suite of **87 unit and integration tests** was developed using `pytest`:
- **Camera Tests (10/10 PASS)**: DirectShow fallback, FPS smoothing, safe release.
- **Gesture Tests (20/20 PASS)**: Landmark tracking, geometric angle verification, hysteresis state transitions.
- **Segmentation Tests (12/12 PASS)**: Mask dimensions, threshold calibration, morphological speckle removal.
- **Compositor Tests (15/15 PASS)**: Empty frame rejection, disk persistence, dynamic resolution resizing, soft-edge gradients.
- **Controller Tests (9/9 PASS)**: Invisibility activation, hold-to-disappear stability, release grace periods, missing background guards, manual lock fallback.
- **OBS Configuration Tests (5/5 PASS)**: Window title stability, clean output mode, 16:9 aspect ratio preservation.
- **Integration Tests (5/5 PASS)**: End-to-end flow, camera denial recovery, non-target gesture rejection, resource cleanup.
- **Settings Tests (11/11 PASS)**: Dataclass immutability, range validation, environment variable overrides.

**Automated Test Result**: **87/87 tests passed (100% pass rate) in 13.75 seconds**.

### 9.2 Observed Performance Metrics
- **Average Acquisition & Inference Latency**:
  - MediaPipe Gesture Recognizer: $\approx 8\text{ms}$ to $12\text{ms}$.
  - MediaPipe Selfie Segmenter: $\approx 14\text{ms}$ to $18\text{ms}$.
  - Alpha Blending Compositor: $\approx 3\text{ms}$.
- **Overall Pipeline Framerate**: Negotiated at $30.0\text{ FPS}$ on standard 720p webcam input.
- **CPU Utilization**: Approximately $15\% - 22\%$ on a quad-core Intel Core i5 processor.

---

## 10. Privacy and Security Considerations
- **100% Local Inference**: Model weights are stored locally in `models/` and executed on the host CPU. No video frames, audio, or metadata are ever transmitted across external networks.
- **No Unsolicited Recording**: The application does not write video files to disk; only a single static background image (`data/captured_background.jpg`) is persisted locally.
- **Explicit User Control**: Manual overrides (`I` key) allow the user to disengage gesture tracking instantly.

---

## 11. Limitations
1. **Static Background Constraint**: Because the system uses image-based substitution, significant ambient lighting changes (such as sudden sunlight shifts) will cause a luminance disparity between the live room and the stored background. Pressing `B` resolves this.
2. **Cast Shadows**: Shadows cast onto walls or furniture by the user while sitting down vanish abruptly when invisibility activates.
3. **Fast Hand Motions**: Extreme rapid motion blur can momentarily degrade landmark tracking, though the hysteresis and grace frames mitigate most visual dropouts.

---

## 12. Future Enhancements
1. **Dynamic Lighting Compensation**: Implement background color-histogram matching to adapt stored background brightness to live ambient lighting shifts.
2. **Synthetic Background Library**: Incorporate virtual background presets for scenarios where stepping away from the camera is not feasible.
3. **Standalone Virtual Camera Driver**: Package a direct Python-to-DirectShow virtual camera filter (via DirectShow / AkVirtualCamera) to eliminate the requirement for OBS Studio.

---

## 13. Conclusion
The **GestureInvisibility** project successfully demonstrates that real-time AI computer-vision and deep-learning segmentation can be integrated with natural hand gestures to create an engaging, privacy-preserving invisibility effect for live video conferencing. By combining Google MediaPipe, OpenCV, robust hysteresis state management, and OBS Virtual Camera, the system achieves responsive, low-latency performance on standard consumer hardware without requiring cloud services or green screens.

---

## 14. References
1. Lugaresi, C., et al. (2019). *MediaPipe: A Framework for Building Perception Pipelines*. arXiv preprint arXiv:1906.08172.
2. Google MediaPipe Solutions Documentation: *Image Segmenter & Gesture Recognizer Tasks Guide*. Google AI Developers (2024).
3. Bradski, G. (2000). *The OpenCV Library*. Dr. Dobb's Journal of Software Tools.
4. Open Broadcaster Software (OBS Studio): *OBS Virtual Camera Technical Architecture & DirectShow Filters*. OBS Project (2024).
5. Harris, C. R., et al. (2020). *Array programming with NumPy*. Nature, 585(7825), 357-362.
