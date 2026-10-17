"""
GestureInvisibility - Main Application Entry Point
==================================================
Stage 3: Real-time AI Person Segmentation & Gesture Recognition Dashboard.

Usage:
    python main.py
    python main.py --view-mode triptych
    python main.py --view-mode overlay --threshold 0.6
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
            pass

import cv2

from config.settings import CameraSettings
from src.camera import CameraManager
from src.gesture_detector import GestureDetector
from src.person_segmenter import PersonSegmenter
from src.web_streamer import WebStreamer

logger = logging.getLogger("GestureInvisibility")


def parse_arguments(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for custom runtime options."""
    parser = argparse.ArgumentParser(
        description="GestureInvisibility Stage 3: Real-Time AI Person Segmentation"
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
        help="Path to gesture_recognizer.task model file.",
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

    # Stage 3 Person Segmentation Arguments
    parser.add_argument(
        "--segmentation-model",
        type=str,
        default="models/selfie_segmenter_landscape.tflite",
        help="Path to selfie_segmenter_landscape.tflite model file.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Person segmentation confidence threshold (0.0 to 1.0, default: 0.5).",
    )
    parser.add_argument(
        "--view-mode",
        type=str,
        choices=["triptych", "live", "mask", "overlay"],
        default="triptych",
        help="Initial visualization layout: 'triptych' (3 panels), 'live', 'mask', or 'overlay'.",
    )
    # Web Browser Streaming Options
    parser.add_argument(
        "--web-port",
        type=int,
        default=5000,
        help="Port for local browser streaming server (default: 5000).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run web streaming server without native desktop GUI window.",
    )
    return parser.parse_args(args)


def run_pipeline(
    settings: CameraSettings,
    show_landmarks: bool = True,
    web_port: int = 5000,
    headless: bool = False,
) -> int:
    """Execute the camera acquisition, gesture recognition, and segmentation pipeline.

    Args:
        settings: Verified camera, gesture, and segmentation configuration.
        show_landmarks: Whether to render hand keypoints and skeleton.
        web_port: Port number for browser streaming server.
        headless: If True, skips native OpenCV window and serves only via web browser.

    Returns:
        Exit status code (0 for clean exit, 1 for fatal error).
    """
    logger.info("Initializing GestureInvisibility Stage 3 Pipeline...")

    camera = CameraManager(settings)
    gesture_detector = GestureDetector(settings)
    person_segmenter = PersonSegmenter(settings)
    web_streamer = WebStreamer(port=web_port)

    current_view_mode = settings.view_mode
    view_modes_cycle = ["triptych", "live", "mask", "overlay"]
    current_threshold = settings.segmentation_threshold

    try:
        # 1. Initialize camera
        if not camera.open():
            logger.error("Unable to open camera index %d. Aborting.", settings.camera_index)
            return 1

        # 2. Initialize MediaPipe Gesture Recognizer
        if not gesture_detector.open():
            logger.error("Unable to initialize MediaPipe Gesture Recognizer. Aborting.")
            return 1

        # 3. Initialize MediaPipe Person Segmenter
        if not person_segmenter.open():
            logger.error("Unable to initialize MediaPipe Person Segmenter. Aborting.")
            return 1

        # 4. Start local web browser streaming server
        web_streamer.start()

        logger.info("=" * 65)
        logger.info("HOW TO VIEW YOUR LIVE VIDEO STREAM:")
        if not headless:
            logger.info("  A) Desktop Window: Look for '%s'", settings.window_title)
        logger.info("  B) Web Browser:    Open http://localhost:%d in Chrome or Edge", web_port)
        logger.info("=" * 65)
        logger.info("Controls: Press 'V' to toggle view modes | 'Q' or 'ESC' to exit")

        if not headless:
            cv2.namedWindow(settings.window_title, cv2.WINDOW_AUTOSIZE)
            cv2.moveWindow(settings.window_title, 40, 40)

        frame_count = 0
        while camera.is_opened():
            success, frame = camera.read_frame()

            if not success or frame is None:
                logger.error("Failed to read video frame from camera.")
                if cv2.waitKey(30) in settings.exit_keys:
                    break
                continue
                if cv2.waitKey(30) in settings.exit_keys:
                    break
                continue

            frame_count += 1

            # 1. Gesture Recognition (Stage 2)
            gesture_res = gesture_detector.process_frame(frame)

            # 2. Person Segmentation (Stage 3)
            seg_res = person_segmenter.segment_frame(
                frame, custom_threshold=current_threshold
            )

            # 3. Prepare View 1: Live Feed with Hand Skeleton & HUD
            live_feed = (
                gesture_detector.draw_landmarks(frame, gesture_res)
                if show_landmarks
                else frame.copy()
            )

            if settings.show_diagnostics:
                live_feed = camera.draw_diagnostics(
                    live_feed,
                    custom_status="Stage 3: AI Person Segmentation",
                    gesture_status=gesture_res.status_text,
                    raw_gesture=gesture_res.raw_gesture,
                    raw_confidence=gesture_res.raw_score,
                    seg_latency_ms=seg_res.inference_time_ms,
                    view_mode=current_view_mode,
                )

            # 4. Prepare View 2: Grayscale Person Binary Mask
            mask_display = cv2.cvtColor(seg_res.binary_mask, cv2.COLOR_GRAY2BGR)

            # 5. Prepare View 3: Person Segmentation Color Overlay
            overlay_display = person_segmenter.create_overlay(frame, seg_res.binary_mask)

            # 6. Compose Final Output according to View Mode
            if current_view_mode == "triptych":
                display_frame = person_segmenter.create_triptych(
                    live_feed,
                    seg_res.binary_mask,
                    overlay_display,
                    target_width=1440,
                )
            elif current_view_mode == "live":
                display_frame = live_feed
            elif current_view_mode == "mask":
                display_frame = mask_display
            elif current_view_mode == "overlay":
                display_frame = overlay_display
            else:
                display_frame = live_feed

            # Always stream latest processed frame to web browser (http://localhost:5000)
            web_streamer.update_frame(display_frame)

            if not headless:
                cv2.imshow(settings.window_title, display_frame)

                # Bring to front on first frame after window is painted
                if frame_count == 1:
                    try:
                        cv2.setWindowProperty(settings.window_title, cv2.WND_PROP_TOPMOST, 1)
                    except Exception:
                        pass

                key = cv2.waitKey(1) & 0xFF
            else:
                time.sleep(0.01)
                key = -1

            # Periodic terminal heartbeat feedback every 60 frames (~2 seconds)
            if frame_count % 60 == 0:
                logger.info(
                    "Streaming live | Frame %d | FPS: %4.1f | Seg: %4.1fms | View: %s | Web: http://localhost:%d",
                    frame_count,
                    camera.fps_counter.fps,
                    seg_res.inference_time_ms,
                    current_view_mode.upper(),
                    web_port,
                )

            # Exit on Q or ESC
            if key in settings.exit_keys:
                logger.info("Exit key pressed (%s). Stopping pipeline...", chr(key) if key < 128 else "ESC")
                break

            # Toggle view mode on 'V' or 'v'
            if key in (ord("v"), ord("V")):
                current_idx = view_modes_cycle.index(current_view_mode)
                current_view_mode = view_modes_cycle[(current_idx + 1) % len(view_modes_cycle)]
                logger.info("View mode switched to: '%s'", current_view_mode.upper())

            # Adjust threshold on '+' (or '=') and '-'
            if key in (ord("+"), ord("=")):
                current_threshold = min(0.95, current_threshold + 0.05)
                logger.info("Segmentation threshold increased to: %.2f", current_threshold)
            elif key in (ord("-"), ord("_")):
                current_threshold = max(0.05, current_threshold - 0.05)
                logger.info("Segmentation threshold decreased to: %.2f", current_threshold)

            # Check if user closed the window with [X] button
            if not headless:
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
        web_streamer.stop()
        person_segmenter.close()
        gesture_detector.close()
        camera.release()
        logger.info("Webcam, GestureDetector, PersonSegmenter, and WebStreamer released. Shutdown complete.")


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
            segmentation_model_path=args.segmentation_model,
            segmentation_threshold=args.threshold,
            view_mode=args.view_mode,
        )
    except ValueError as val_err:
        logger.error("Invalid configuration parameter: %s", val_err)
        sys.exit(1)

    exit_code = run_pipeline(
        settings,
        show_landmarks=not args.no_landmarks,
        web_port=args.web_port,
        headless=args.headless,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
