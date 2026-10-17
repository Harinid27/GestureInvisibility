"""Core source code package for GestureInvisibility."""

from src.background_manager import BackgroundManager
from src.camera import CameraManager, FPSCounter
from src.compositor import InvisibilityCompositor
from src.gesture_detector import (
    GestureDetector,
    GestureDetectionResult,
    GestureSmoother,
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
    "FPSCounter",
    "GestureDetector",
    "GestureDetectionResult",
    "GestureSmoother",
    "InvisibilityCompositor",
    "PersonSegmenter",
    "SegmentationResult",
    "ensure_segmenter_model",
    "WebStreamer",
]
