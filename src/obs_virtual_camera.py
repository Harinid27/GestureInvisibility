# src/obs_virtual_camera.py
"""Utility for streaming composited frames to a virtual webcam (OBS, Google Meet, etc.).

The function `stream_to_virtual_camera` captures frames from the existing pipeline
(`CameraManager`, `PersonSegmenter`, `InvisibilityController`, `InvisibilityCompositor`)
and writes them to a virtual camera using the `pyvirtualcam` library.

If `pyvirtualcam` is not installed, the function degrades gracefully and logs a
warning – this keeps the core application functional on systems without the
virtual‑camera dependency.

Typical usage (e.g. in `main.py`):
```python
from src.obs_virtual_camera import stream_to_virtual_camera

# After initializing the pipeline components …
stream_to_virtual_camera(
    camera_manager,   # src.camera.CameraManager instance
    segmenter,        # src.person_segmenter.PersonSegmenter instance
    invisibility_controller,
    compositor,
    fps=30,
    width=1280,
    height=720,
)
```
"""

import logging
from typing import Optional

logger = logging.getLogger("OBS_VirtualCamera")


def _import_pyvirtualcam():
    try:
        import pyvirtualcam  # type: ignore
        return pyvirtualcam
    except Exception as exc:
        logger.warning("pyvirtualcam not available (%s). Virtual camera output disabled.", exc)
        return None


def stream_to_virtual_camera(
    camera_manager,
    segmenter,
    invisibility_controller,
    compositor,
    fps: int = 30,
    width: int = 1280,
    height: int = 720,
    max_frames: Optional[int] = None,
) -> None:
    """Stream composited frames to a virtual webcam.

    Parameters
    ----------
    camera_manager: src.camera.CameraManager
        Provides live frames via ``read_frame``.
    segmenter: src.person_segmenter.PersonSegmenter
        Used to obtain the person mask for each frame.
    invisibility_controller: src.invisibility_controller.InvisibilityController
        Controls the invisible/visible state.
    compositor: src.compositor.InvisibilityCompositor
        Performs background replacement on the frame.
    fps: int, optional
        Desired virtual‑camera frame rate.
    width, height: int, optional
        Output resolution (must match the virtual‑camera driver settings).
    max_frames: int | None, optional
        If provided, the stream stops after this many frames – useful for testing.
    """
    pyvirtualcam = _import_pyvirtualcam()
    if pyvirtualcam is None:
        logger.info("Virtual camera streaming aborted because pyvirtualcam is unavailable.")
        return

    logger.info("Starting virtual‑camera stream: %dx%d @ %d FPS", width, height, fps)
    with pyvirtualcam.Camera(width=width, height=height, fps=fps) as cam:
        frame_count = 0
        while True:
            # Acquire a live frame from the webcam
            live_frame = camera_manager.read_frame()
            if live_frame is None:
                logger.warning("No frame received from CameraManager; ending stream.")
                break

            # Obtain segmentation mask
            seg_res = segmenter.segment_frame(live_frame)
            mask = seg_res.binary_mask

            # Update invisibility state if required (e.g., based on gestures)
            # For now we simply forward the current controller state.
            compositor.set_invisible(invisibility_controller.is_invisible)

            # Composite the frame (hard or soft edges based on settings)
            output_frame, _ = compositor.composite(live_frame, mask)

            # pyvirtualcam expects RGB order
            rgb_frame = output_frame[:, :, ::-1]
            cam.send(rgb_frame)
            cam.sleep_until_next_frame()

            frame_count += 1
            if max_frames is not None and frame_count >= max_frames:
                logger.info("Reached max_frames (%d); stopping virtual‑camera stream.", max_frames)
                break
    logger.info("Virtual‑camera stream terminated.")
