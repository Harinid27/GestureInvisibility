"""
GestureInvisibility - Settings and Configuration Module
=======================================================
This module defines centralized, typed configuration parameters for webcam
capture, preview window management, runtime diagnostics, MediaPipe
gesture recognition, real-time person segmentation, and background compositing.

Separating configuration from application logic adheres to the Single
Responsibility Principle and makes testing straightforward.
"""

from dataclasses import dataclass, field
import os
from typing import Tuple


@dataclass(frozen=True)
class CameraSettings:
    """Immutable configuration dataclass for webcam capture, display, gestures, segmentation, and compositing.

    Attributes:
        camera_index: Device index for cv2.VideoCapture (default 0 for primary webcam).
        frame_width: Requested frame width in pixels.
        frame_height: Requested frame height in pixels.
        target_fps: Target acquisition framerate.
        window_title: Window title for OpenCV highgui preview.
        show_diagnostics: If True, overlays real-time FPS, resolution, and HUD on the feed.
        exit_keys: ASCII / key codes that trigger application exit (e.g., 'q', 'Q', ESC).
        gesture_model_path: Relative or absolute path to MediaPipe gesture_recognizer.task model file.
        min_hand_detection_confidence: Minimum confidence score for hand detection (0.0 to 1.0).
        min_hand_presence_confidence: Minimum confidence score for hand presence (0.0 to 1.0).
        min_tracking_confidence: Minimum confidence score for landmark tracking (0.0 to 1.0).
        gesture_activation_frames: Consecutive frames of Victory sign needed to confirm activation.
        gesture_deactivation_frames: Consecutive frames of absence needed to confirm deactivation.
        target_gesture: Category name of target gesture (default "Victory" for Peace sign).
        segmentation_model_path: Path to MediaPipe selfie_segmenter_landscape.tflite model file.
        segmentation_threshold: Threshold probability for classifying a pixel as person (0.0 to 1.0).
        segmentation_overlay_color: BGR color tuple for segmentation tint overlay (default bright mint).
        segmentation_overlay_alpha: Opacity blending factor for person overlay (0.0 to 1.0).
        view_mode: Default visualization layout ('triptych', 'live', 'mask', 'overlay', 'composite').
        background_storage_path: Path to locally persist captured empty background frame.
        invisibility_soft_edges: If True, applies Gaussian feathering to mask boundaries to prevent harsh edges.
        invisibility_feather_radius: Odd integer kernel size for edge feathering (e.g., 5 or 7).
        default_invisibility_state: Initial invisibility state (False = VISIBLE, True = INVISIBLE).
    """

    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    target_fps: int = 30
    window_title: str = "GestureInvisibility - Webcam Test"
    show_diagnostics: bool = True
    exit_keys: Tuple[int, ...] = field(default=(ord("q"), ord("Q"), 27))

    # Stage 2: Gesture Detection & Temporal Smoothing Settings
    gesture_model_path: str = "models/gesture_recognizer.task"
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    gesture_activation_frames: int = 2
    gesture_deactivation_frames: int = 3
    target_gesture: str = "Victory"

    # Stage 3: Person Segmentation Settings
    segmentation_model_path: str = "models/selfie_segmenter_landscape.tflite"
    segmentation_threshold: float = 0.40
    segmentation_overlay_color: Tuple[int, int, int] = (0, 255, 128)
    segmentation_overlay_alpha: float = 0.45
    view_mode: str = "triptych"
    filter_background_noise: bool = True

    # Stage 4 & 5: Background Compositing & Gesture Invisibility Settings
    background_storage_path: str = "data/captured_background.jpg"
    invisibility_soft_edges: bool = True
    invisibility_feather_radius: int = 5
    default_invisibility_state: bool = False
    invisibility_release_grace_frames: int = 2
    virtual_camera: bool = False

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

        # Validate confidence scores
        for name, val in [
            ("min_hand_detection_confidence", self.min_hand_detection_confidence),
            ("min_hand_presence_confidence", self.min_hand_presence_confidence),
            ("min_tracking_confidence", self.min_tracking_confidence),
            ("segmentation_threshold", self.segmentation_threshold),
            ("segmentation_overlay_alpha", self.segmentation_overlay_alpha),
        ]:
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0, got {val}")

        # Validate temporal confirmation thresholds
        if self.gesture_activation_frames < 1:
            raise ValueError(
                f"gesture_activation_frames must be >= 1, got {self.gesture_activation_frames}"
            )
        if self.gesture_deactivation_frames < 1:
            raise ValueError(
                f"gesture_deactivation_frames must be >= 1, got {self.gesture_deactivation_frames}"
            )
        if not self.gesture_model_path.strip():
            raise ValueError("gesture_model_path cannot be empty or blank")
        if not self.segmentation_model_path.strip():
            raise ValueError("segmentation_model_path cannot be empty or blank")
        if not self.background_storage_path.strip():
            raise ValueError("background_storage_path cannot be empty or blank")
        if not self.target_gesture.strip():
            raise ValueError("target_gesture cannot be empty or blank")
        if self.view_mode not in ("triptych", "live", "mask", "overlay", "composite"):
            raise ValueError(
                f"view_mode must be one of ('triptych', 'live', 'mask', 'overlay', 'composite'), got {self.view_mode}"
            )
        if self.invisibility_feather_radius < 1 or self.invisibility_feather_radius % 2 == 0:
            raise ValueError(
                f"invisibility_feather_radius must be a positive odd integer, got {self.invisibility_feather_radius}"
            )
        if self.invisibility_release_grace_frames < 0:
            raise ValueError(
                f"invisibility_release_grace_frames must be non-negative, got {self.invisibility_release_grace_frames}"
            )


def get_default_settings() -> CameraSettings:
    """Return default CameraSettings, allowing environment variable overrides.

    Supported environment variables:
        GESTURE_CAMERA_INDEX: int
        GESTURE_FRAME_WIDTH: int
        GESTURE_FRAME_HEIGHT: int
        GESTURE_TARGET_FPS: int
        GESTURE_MODEL_PATH: str
        GESTURE_ACTIVATION_FRAMES: int
        GESTURE_DEACTIVATION_FRAMES: int
        GESTURE_RELEASE_GRACE_FRAMES: int
        GESTURE_SEG_MODEL_PATH: str
        GESTURE_SEG_THRESHOLD: float
        GESTURE_VIEW_MODE: str
        GESTURE_BG_STORAGE_PATH: str

    Returns:
        CameraSettings instance populated with default or overridden values.
    """
    camera_index = int(os.environ.get("GESTURE_CAMERA_INDEX", "0"))
    frame_width = int(os.environ.get("GESTURE_FRAME_WIDTH", "1280"))
    frame_height = int(os.environ.get("GESTURE_FRAME_HEIGHT", "720"))
    target_fps = int(os.environ.get("GESTURE_TARGET_FPS", "30"))
    model_path = os.environ.get("GESTURE_MODEL_PATH", "models/gesture_recognizer.task")
    act_frames = int(os.environ.get("GESTURE_ACTIVATION_FRAMES", "3"))
    deact_frames = int(os.environ.get("GESTURE_DEACTIVATION_FRAMES", "5"))
    grace_frames = int(os.environ.get("GESTURE_RELEASE_GRACE_FRAMES", "2"))
    seg_model_path = os.environ.get(
        "GESTURE_SEG_MODEL_PATH", "models/selfie_segmenter_landscape.tflite"
    )
    seg_threshold = float(os.environ.get("GESTURE_SEG_THRESHOLD", "0.5"))
    view_mode = os.environ.get("GESTURE_VIEW_MODE", "triptych")
    bg_storage = os.environ.get("GESTURE_BG_STORAGE_PATH", "data/captured_background.jpg")

    return CameraSettings(
        camera_index=camera_index,
        frame_width=frame_width,
        frame_height=frame_height,
        target_fps=target_fps,
        gesture_model_path=model_path,
        gesture_activation_frames=act_frames,
        gesture_deactivation_frames=deact_frames,
        invisibility_release_grace_frames=grace_frames,
        segmentation_model_path=seg_model_path,
        segmentation_threshold=seg_threshold,
        view_mode=view_mode,
        background_storage_path=bg_storage,
    )
