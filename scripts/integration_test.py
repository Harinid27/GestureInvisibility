# scripts/integration_test.py
"""Phase 5 – End‑to‑end integration test and metrics collection.

Runs the full invisibility pipeline on a synthetic test frame for a configurable
number of iterations, records latency/FPS and writes a JSON summary to
`metrics/integration_metrics.json`.
"""

import json
import os
import time
from pathlib import Path
import numpy as np

# Project imports
from config.settings import get_default_settings
from src.camera import CameraManager
from src.gesture_detector import GestureDetector
from src.person_segmenter import PersonSegmenter
from src.background_manager import BackgroundManager
from src.compositor import InvisibilityCompositor
from src.invisibility_controller import InvisibilityController

# ---------------------------------------------------------------------------
# Configuration – number of synthetic frames to process (default: 30)
# ---------------------------------------------------------------------------
NUM_FRAMES = int(os.getenv("INTEGRATION_NUM_FRAMES", "30"))

# ---------------------------------------------------------------------------
# Create a settings instance (default values are sufficient for the test)
# ---------------------------------------------------------------------------
settings = get_default_settings()

# ---------------------------------------------------------------------------
# Synthetic test frame – uniform gray image
# ---------------------------------------------------------------------------
TEST_FRAME = np.full((settings.frame_height, settings.frame_width, 3), 127, dtype=np.uint8)

# ---------------------------------------------------------------------------
# Initialise pipeline components
# ---------------------------------------------------------------------------
camera = CameraManager(settings)

def _mock_read_frame():
    """Yield the synthetic frame NUM_FRAMES times, then stop."""
    for _ in range(NUM_FRAMES):
        yield True, TEST_FRAME.copy()
    while True:
        yield False, None

_read_iter = _mock_read_frame()
camera.read_frame = lambda: next(_read_iter)  # type: ignore

gesture_detector = GestureDetector(settings)
person_segmenter = PersonSegmenter(settings)
background_manager = BackgroundManager(settings)
background_manager.has_background = True  # Assume background captured
compositor = InvisibilityCompositor(settings, background_manager)
controller = InvisibilityController(
    settings=settings,
    release_grace_frames=settings.invisibility_release_grace_frames,
)

# ---------------------------------------------------------------------------
# Run the pipeline for NUM_FRAMES iterations, measuring performance
# ---------------------------------------------------------------------------
processed = 0
start = time.time()
while True:
    success, frame = camera.read_frame()
    if not success or frame is None:
        break
    # Gesture detection (no hand data)
    gesture_res = gesture_detector.process_frame(frame)
    # Person segmentation
    seg_res = person_segmenter.segment_frame(frame)
    # Invisibility decision
    ctrl_status = controller.update(gesture_res, has_background=background_manager.has_background)
    # Composite output (discarded)
    _ = compositor.composite(
        frame,
        seg_res.binary_mask,
        confidence_mask=seg_res.confidence_mask,
        force_invisible=ctrl_status.is_invisible,
    )
    processed += 1

elapsed = time.time() - start
fps = processed / elapsed if elapsed > 0 else 0.0

metrics = {
    "frames_processed": processed,
    "total_time_sec": elapsed,
    "average_fps": fps,
    "settings": {
        "frame_width": settings.frame_width,
        "frame_height": settings.frame_height,
        "target_fps": settings.target_fps,
    },
}

# Write metrics to disk (ensure directory exists)
metrics_dir = Path("metrics")
metrics_dir.mkdir(parents=True, exist_ok=True)
metrics_path = metrics_dir / "integration_metrics.json"
metrics_path.write_text(json.dumps(metrics, indent=2))

print(f"Integration test completed: {processed} frames in {elapsed:.2f}s ({fps:.2f} FPS)")
print(f"Metrics written to {metrics_path}")
