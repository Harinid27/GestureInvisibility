"""
GestureInvisibility - Main Application Entry Point
==================================================
Stage 1: Environment verification, configuration, and webcam preview test.

Usage:
    python main.py
    python main.py --camera-index 0 --width 1280 --height 720
"""

import argparse
import logging
import sys
from typing import List, Optional

import cv2

from config.settings import CameraSettings
from src.camera import CameraManager

logger = logging.getLogger("GestureInvisibility")


def parse_arguments(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for custom runtime options."""
    parser = argparse.ArgumentParser(
        description="GestureInvisibility Stage 1: Webcam Preview and Diagnostic Test"
    )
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
        help="Disable on-screen diagnostics overlay (FPS, resolution).",
    )
    return parser.parse_args(args)


def run_preview(settings: CameraSettings) -> int:
    """Execute the live webcam preview loop with diagnostic overlay and clean shutdown.

    Args:
        settings: Verified camera configuration.

    Returns:
        Exit status code (0 for clean exit, 1 for fatal error).
    """
    logger.info("Initializing GestureInvisibility Stage 1...")
    logger.info("Target window: '%s'", settings.window_title)

    camera = CameraManager(settings)

    try:
        if not camera.open():
            logger.error(
                "Unable to open camera index %d. Aborting preview loop.",
                settings.camera_index,
            )
            return 1

        cv2.namedWindow(settings.window_title, cv2.WINDOW_NORMAL)
        logger.info(
            "Webcam preview active. Press 'Q' or 'ESC' in the preview window to exit."
        )

        while camera.is_opened():
            success, frame = camera.read_frame()

            if not success or frame is None:
                logger.error("Failed to read video frame from camera.")
                # Give camera driver a brief moment in case of transient drop
                if cv2.waitKey(30) in settings.exit_keys:
                    break
                continue

            # Render diagnostics banner if enabled
            display_frame = (
                camera.draw_diagnostics(frame)
                if settings.show_diagnostics
                else frame
            )

            cv2.imshow(settings.window_title, display_frame)

            # Wait for key press (1 millisecond)
            key = cv2.waitKey(1) & 0xFF

            # Exit on Q, ESC, or if the user clicks window close (X) button
            if key in settings.exit_keys:
                logger.info("Exit key pressed (%s). Stopping preview...", chr(key) if key < 128 else "ESC")
                break

            # Check if user closed the OpenCV window via GUI [X] button
            try:
                if cv2.getWindowProperty(settings.window_title, cv2.WND_PROP_VISIBLE) < 1:
                    logger.info("Window close button clicked. Exiting...")
                    break
            except cv2.error:
                # Window might have been destroyed
                break

        return 0

    except KeyboardInterrupt:
        logger.info("Application interrupted by user (Ctrl+C). Cleaning up...")
        return 0
    except Exception as exc:
        logger.exception("Unexpected error occurred in preview loop: %s", exc)
        return 1
    finally:
        # Guarantee hardware release and window destruction
        camera.release()
        logger.info("Webcam released and application shutdown complete.")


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
        )
    except ValueError as val_err:
        logger.error("Invalid configuration parameter: %s", val_err)
        sys.exit(1)

    exit_code = run_preview(settings)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
