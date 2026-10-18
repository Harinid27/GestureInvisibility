"""Core source code package for GestureInvisibility."""

from src.background_manager import BackgroundManager
from src.camera import CameraManager, FPSCounter
from src.compositor import InvisibilityCompositor
from src.gesture_detector import (
    GestureDetector,
    GestureDetectionResult,
    GestureSmoother,
)
from src.invisibility_controller import (
    ControllerStatus,
    InvisibilityController,
    InvisibilityMode,
    TriggerSource,
)
from src.person_segmenter import (
    PersonSegmenter,
    SegmentationResult,
    ensure_segmenter_model,
)
from src.web_streamer import WebStreamer

__all__ = [
    "BackgroundManager",
    "CameraManager",
    "ControllerStatus",
    "FPSCounter",
    "GestureDetector",
    "GestureDetectionResult",
    "GestureSmoother",
    "InvisibilityCompositor",
    "InvisibilityController",
    "InvisibilityMode",
    "PersonSegmenter",
    "SegmentationResult",
    "TriggerSource",
    "ensure_segmenter_model",
    "WebStreamer",
]
