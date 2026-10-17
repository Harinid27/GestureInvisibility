"""
GestureInvisibility - Settings and Configuration Module
=======================================================
This module defines centralized, typed configuration parameters for webcam
capture, preview window management, and runtime diagnostics.

Separating configuration from application logic adheres to the Single
Responsibility Principle and makes testing straightforward.
"""

from dataclasses import dataclass, field
import os
from typing import Tuple


@dataclass(frozen=True)
class CameraSettings:
    """Immutable configuration dataclass for webcam capture and display settings.

    Attributes:
        camera_index: Device index for cv2.VideoCapture (default 0 for primary webcam).
        frame_width: Requested frame width in pixels.
        frame_height: Requested frame height in pixels.
        target_fps: Target acquisition framerate.
        window_title: Window title for OpenCV highgui preview.
        show_diagnostics: If True, overlays real-time FPS and resolution on the feed.
        exit_keys: ASCII / key codes that trigger application exit (e.g., 'q', 'Q', ESC).
    """

    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    target_fps: int = 30
    window_title: str = "GestureInvisibility - Webcam Test"
    show_diagnostics: bool = True
    exit_keys: Tuple[int, ...] = field(default=(ord("q"), ord("Q"), 27))

    def __post_init__(self) -> None:
        """Validate configuration parameters upon initialization."""
        if self.camera_index < 0:
            raise ValueError(f"camera_index must be non-negative, got {self.camera_index}")
        if self.frame_width <= 0:
            raise ValueError(f"frame_width must be positive, got {self.frame_width}")
        if self.frame_height <= 0:
            raise ValueError(f"frame_height must be positive, got {self.frame_height}")
        if self.target_fps <= 0:
            raise ValueError(f"target_fps must be positive, got {self.target_fps}")
        if not self.window_title.strip():
            raise ValueError("window_title cannot be empty or blank")


def get_default_settings() -> CameraSettings:
    """Return default CameraSettings, allowing environment variable overrides.

    Supported environment variables:
        GESTURE_CAMERA_INDEX: int
        GESTURE_FRAME_WIDTH: int
        GESTURE_FRAME_HEIGHT: int
        GESTURE_TARGET_FPS: int

    Returns:
        CameraSettings instance populated with default or overridden values.
    """
    camera_index = int(os.environ.get("GESTURE_CAMERA_INDEX", "0"))
    frame_width = int(os.environ.get("GESTURE_FRAME_WIDTH", "1280"))
    frame_height = int(os.environ.get("GESTURE_FRAME_HEIGHT", "720"))
    target_fps = int(os.environ.get("GESTURE_TARGET_FPS", "30"))

    return CameraSettings(
        camera_index=camera_index,
        frame_width=frame_width,
        frame_height=frame_height,
        target_fps=target_fps,
    )
