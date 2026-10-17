"""Core source code package for GestureInvisibility."""

from src.camera import CameraManager, FPSCounter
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
    "CameraManager",
    "FPSCounter",
    "GestureDetector",
    "GestureDetectionResult",
    "GestureSmoother",
    "PersonSegmenter",
    "SegmentationResult",
    "ensure_segmenter_model",
    "WebStreamer",
]
