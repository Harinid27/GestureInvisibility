# DLCV_PIPELINE.md

## Overview

**Gesture‑Invisibility System** – a real‑time pipeline that uses a webcam to capture video, detects hand gestures with MediaPipe, segments the person from the background, and composites a new background (or virtual camera output) to make the user appear invisible when the *peace* gesture is shown.

## Stages

| Stage | Description | Key Modules |
|------|--------------|--------------|
| **1 – Camera acquisition** | Capture frames from a webcam, optionally resize. | `src.camera.CameraManager` |
| **2 – Gesture detection** | MediaPipe Hand‑Landmark model identifies gestures, applies temporal smoothing. | `src.gesture_detector.GestureDetector` |
| **3 – Person segmentation** | MediaPipe Selfie‑Segmenter produces a binary mask of the person. | `src.person_segmenter.PersonSegmenter` |
| **4 – Background handling** | Capture an empty‑room background image and store it on disk. | `src.background_manager.BackgroundManager` |
| **5 – Invisibility controller** | State‑machine decides when to hide the person based on the target gesture and background availability. | `src.invisibility_controller.InvisibilityController` |
| **6 – Compositing** | Replace the person region with the captured background (hard or soft edges). | `src.compositor.InvisibilityCompositor` |
| **7 – Output** | Show the result in an OpenCV window, stream via a local web server, or send to a virtual camera (OBS/Google Meet). | `src.web_streamer.WebStreamer`, `src.obs_virtual_camera.stream_to_virtual_camera` |

## Configuration

All runtime options are exposed via command‑line arguments (`main.py`).  Important flags for the external examiner:

- `--window‑title` – title of the OpenCV preview window (used for OBS window capture).
- `--clean‑output` – hide all diagnostic overlays for a pristine video stream.
- `--virtual‑camera` – enable virtual‑camera output using **pyvirtualcam**.
- `--view‑mode` – choose layout: `triptych`, `composite`, `live`, `mask`, `overlay`.

## Data Flow Diagram

```mermaid
flowchart LR
    Cam[CameraManager] --> Gest[GestureDetector]
    Cam --> Seg[PersonSegmenter]
    Gest --> Ctrl[InvisibilityController]
    Seg --> Comp[InvisibilityCompositor]
    Ctrl --> Comp
    Comp --> Display[OpenCV Window / WebStreamer / VirtualCam]
```

---

*Prepared for the Deep Learning Computer Vision (DLCV) external examiner.*
