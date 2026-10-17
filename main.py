"""
GestureInvisibility - Main Application Entry Point
==================================================
Stage 2: Real-time peace/Victory gesture recognition with temporal hysteresis smoothing.

Usage:
    python main.py
    python main.py --camera-index 0 --width 1280 --height 720
    python main.py --activation-frames 3 --deactivation-frames 5
"""

import argparse
import logging
import os
from pathlib import Path
import subprocess
import sys
from typing import List, Optional

# --- Virtual Environment Auto-Detection (Trampoline) ---
# If executed using an external environment (e.g. Anaconda base),
# automatically re-exec using the project's dedicated .venv interpreter.
_venv_python = Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe"
if _venv_python.exists():
    _current_python = Path(sys.executable).resolve()
    if _current_python != _venv_python.resolve() and not os.environ.get("_GESTURE_IN_TRAMPOLINE"):
        os.environ["_GESTURE_IN_TRAMPOLINE"] = "1"
        try:
            exit_code = subprocess.call([str(_venv_python)] + sys.argv)
            sys.exit(exit_code)
        except Exception:
            pass  # Fall through to normal execution if subprocess fails

import cv2

from config.settings import CameraSettings
from src.camera import CameraManager
from src.gesture_detector import GestureDetector

logger = logging.getLogger("GestureInvisibility")


def parse_arguments(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for custom runtime options."""
    parser = argparse.ArgumentParser(
        description="GestureInvisibility Stage 2: Real-Time Peace Sign Detection"
    )
    # Stage 1 Camera Arguments
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Camera device index (default: 0).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Requested capture width in pixels (default: 1280).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Requested capture height in pixels (default: 720).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Requested target framerate (default: 30).",
    )
    parser.add_argument(
        "--no-diagnostics",
        action="store_true",
        help="Disable on-screen diagnostics overlay (FPS, resolution, HUD).",
    )

    # Stage 2 Gesture Detection Arguments
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/gesture_recognizer.task",
        help="Path to gesture_recognizer.task model file (default: models/gesture_recognizer.task).",
    )
    parser.add_argument(
        "--activation-frames",
        type=int,
        default=3,
        help="Consecutive frames of Victory gesture required to activate (default: 3).",
    )
    parser.add_argument(
        "--deactivation-frames",
        type=int,
        default=5,
        help="Consecutive frames of absence required to deactivate (default: 5).",
    )
    parser.add_argument(
        "--no-landmarks",
        action="store_true",
        help="Disable hand landmarks and skeleton visualization.",
    )
    return parser.parse_args(args)


def run_pipeline(settings: CameraSettings, show_landmarks: bool = True) -> int:
    """Execute the camera acquisition and gesture recognition pipeline.

    Args:
        settings: Verified camera and gesture configuration.
        show_landmarks: Whether to render hand keypoints and skeleton.

    Returns:
        Exit status code (0 for clean exit, 1 for fatal error).
    """
    logger.info("Initializing GestureInvisibility Stage 2 Pipeline...")
    logger.info("Target window: '%s'", settings.window_title)

    camera = CameraManager(settings)
    gesture_detector = GestureDetector(settings)

    try:
        # 1. Initialize camera
        if not camera.open():
            logger.error(
                "Unable to open camera index %d. Aborting pipeline.",
                settings.camera_index,
            )
            return 1

        # 2. Initialize MediaPipe Gesture Recognizer
        if not gesture_detector.open():
            logger.error("Unable to initialize MediaPipe Gesture Recognizer. Aborting.")
            return 1

        # Create window with auto-sizing to prevent 0x0 collapsed windows
        cv2.namedWindow(settings.window_title, cv2.WINDOW_AUTOSIZE)
        # Position window near top-left of primary screen (80, 80)
        cv2.moveWindow(settings.window_title, 80, 80)

        logger.info(
            "Live gesture recognition active. Show a Peace/Victory sign to test! (Press 'Q' or 'ESC' to exit)."
        )

        frame_count = 0
        while camera.is_opened():
            success, frame = camera.read_frame()

            if not success or frame is None:
                logger.error("Failed to read video frame from camera.")
                if cv2.waitKey(30) in settings.exit_keys:
                    break
                continue

            frame_count += 1

            # Run real-time gesture recognition (synchronous VIDEO mode)
            gesture_res = gesture_detector.process_frame(frame)

            # Draw hand skeleton and keypoints if enabled
            processed_frame = (
                gesture_detector.draw_landmarks(frame, gesture_res)
                if show_landmarks
                else frame
            )

            # Render HUD diagnostics and top-center status banner if enabled
            display_frame = (
                camera.draw_diagnostics(
                    processed_frame,
                    custom_status="Stage 2: Gesture Detection",
                    gesture_status=gesture_res.status_text,
                    raw_gesture=gesture_res.raw_gesture,
                    raw_confidence=gesture_res.raw_score,
                )
                if settings.show_diagnostics
                else processed_frame
            )

            cv2.imshow(settings.window_title, display_frame)

            # Bring to front on first frame after window is painted
            if frame_count == 1:
                try:
                    cv2.setWindowProperty(settings.window_title, cv2.WND_PROP_TOPMOST, 1)
                except Exception:
                    pass

            # Periodic terminal heartbeat feedback every 60 frames (~2 seconds)
            if frame_count % 60 == 0:
                logger.info(
                    "Streaming live | Frame %d | FPS: %4.1f | Status: %s | Window: '%s'",
                    frame_count,
                    camera.fps_counter.fps,
                    gesture_res.status_text,
                    settings.window_title,
                )

            key = cv2.waitKey(1) & 0xFF

            # Exit on Q or ESC
            if key in settings.exit_keys:
                logger.info("Exit key pressed (%s). Stopping pipeline...", chr(key) if key < 128 else "ESC")
                break

            # Check if user clicked window close button [X]
            try:
                if cv2.getWindowProperty(settings.window_title, cv2.WND_PROP_AUTOSIZE) < 0:
                    logger.info("Window close button clicked. Exiting...")
                    break
            except Exception:
                logger.info("Window closed by user. Exiting...")
                break

        return 0

    except KeyboardInterrupt:
        logger.info("Application interrupted by user (Ctrl+C). Cleaning up...")
        return 0
    except Exception as exc:
        logger.exception("Unexpected error occurred in pipeline loop: %s", exc)
        return 1
    finally:
        # Guarantee both camera hardware and MediaPipe resources are cleaned up
        gesture_detector.close()
        camera.release()
        logger.info("Webcam and MediaPipe resources released. Shutdown complete.")


def main() -> None:
    """Entry point for command line execution."""
    args = parse_arguments()
    try:
        settings = CameraSettings(
            camera_index=args.camera_index,
            frame_width=args.width,
            frame_height=args.height,
            target_fps=args.fps,
            show_diagnostics=not args.no_diagnostics,
            gesture_model_path=args.model_path,
            gesture_activation_frames=args.activation_frames,
            gesture_deactivation_frames=args.deactivation_frames,
        )
    except ValueError as val_err:
        logger.error("Invalid configuration parameter: %s", val_err)
        sys.exit(1)

    exit_code = run_pipeline(settings, show_landmarks=not args.no_landmarks)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
