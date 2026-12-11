"""Core source code package for GestureInvisibility."""

# Lazy imports to avoid heavy optional dependencies during package import.
try:
    from src.background_manager import BackgroundManager
except Exception:
    BackgroundManager = None

try:
    from src.camera import CameraManager, FPSCounter
except Exception:
    CameraManager = None
    FPSCounter = None

try:
    from src.compositor import InvisibilityCompositor
except Exception:
    InvisibilityCompositor = None

try:
    from src.gesture_detector import (
        GestureDetector,
        GestureDetectionResult,
        GestureSmoother,
    )
except Exception:
    GestureDetector = None
    GestureDetectionResult = None
    GestureSmoother = None

try:
    from src.invisibility_controller import (
        ControllerStatus,
        InvisibilityController,
        InvisibilityMode,
        TriggerSource,
    )
except Exception:
    ControllerStatus = None
    InvisibilityController = None
    InvisibilityMode = None
    TriggerSource = None

try:
    from src.person_segmenter import (
        PersonSegmenter,
        SegmentationResult,
        ensure_segmenter_model,
    )
except Exception:
    PersonSegmenter = None
    SegmentationResult = None
    ensure_segmenter_model = None

try:
    from src.web_streamer import WebStreamer
except Exception:
    WebStreamer = None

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
