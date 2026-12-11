"""
GestureInvisibility - Main Application Entry Point
==================================================
Stage 4: Real-Time Invisibility Effect via Person-Background Compositing.

Usage:
    python main.py
    python main.py --view-mode triptych
    python main.py --view-mode composite
"""

import argparse
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, List, Optional, Sequence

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
import numpy as np

from config.settings import CameraSettings
from src.background_manager import BackgroundManager
from src.camera import CameraManager
from src.compositor import InvisibilityCompositor
from src.gesture_detector import GestureDetector
from src.invisibility_controller import (
    ControllerStatus,
    InvisibilityController,
    InvisibilityMode,
    TriggerSource,
)
from src.person_segmenter import PersonSegmenter
from src.web_streamer import WebStreamer

logger = logging.getLogger("GestureInvisibility")


def parse_arguments(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for custom runtime options."""
    parser = argparse.ArgumentParser(
        description="GestureInvisibility: Peace-Sign-Controlled Invisibility & OBS Virtual Camera (Stages 5 & 6)"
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
        default=2,
        help="Consecutive frames of Victory gesture required to activate (default: 2).",
    )
    parser.add_argument(
        "--deactivation-frames",
        type=int,
        default=3,
        help="Consecutive frames of absence required to deactivate (default: 3).",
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
        default=0.40,
        help="Person segmentation confidence threshold (0.0 to 1.0, default: 0.40).",
    )
    parser.add_argument(
        "--view-mode",
        "--view",
        type=str,
        choices=["triptych", "composite", "live", "mask", "overlay"],
        default="composite",
        help="Initial visualization layout: 'composite' (1 screen for OBS, default), 'triptych' (3 panels), 'live', 'mask', or 'overlay'.",
    )

    # Stage 4 Invisibility & Background Arguments
    parser.add_argument(
        "--background-path",
        type=str,
        default="data/captured_background.jpg",
        help="Path to store or load captured empty background image.",
    )
    parser.add_argument(
        "--hard-edges",
        action="store_true",
        help="Use hard binary replacement instead of soft Gaussian feathering.",
    )
    parser.add_argument(
        "--feather-radius",
        type=int,
        default=5,
        help="Kernel size for boundary feathering (default: 5).",
    )

    # Stage 5 & 6 Invisibility & OBS Virtual Camera Options
    parser.add_argument(
        "--window-title",
        type=str,
        default="GestureInvisibility Output",
        help="Dedicated title for the preview window (used for OBS Window Capture, default: 'GestureInvisibility Output').",
    )
    parser.add_argument(
        "--grace-frames",
        type=int,
        default=2,
        help="Consecutive frames of grace to hold invisibility on brief gesture dropouts (default: 2).",
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        default=True,
        help="Start in Clean OBS Mode with diagnostic HUD hidden (default: True, ideal for Google Meet).",
    )
    parser.add_argument(
        "--show-hud",
        action="store_true",
        default=False,
        help="Show diagnostic HUD overlays on the desktop preview window.",
    )

    # Web Browser Streaming Options
    parser.add_argument(
        "--virtual-camera",
        action="store_true",
        help="Stream composited output to a virtual webcam using pyvirtualcam (OBS/Google Meet).",
    )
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
    clean_output: bool = False,
) -> int:
    """Execute the camera acquisition, gesture recognition, segmentation, and compositing pipeline.

    Args:
        settings: Verified camera, gesture, segmentation, and background configuration.
        show_landmarks: Whether to render hand keypoints and skeleton.
        web_port: Port number for browser streaming server.
        headless: If True, skips native OpenCV window and serves only via web browser.
        clean_output: If True, hides diagnostic HUD overlays for pristine OBS capture.

    Returns:
        Exit status code (0 for clean exit, 1 for fatal error).
    """
    logger.info("Initializing GestureInvisibility Stage 5 & 6 Pipeline...")

    camera = CameraManager(settings)
    gesture_detector = GestureDetector(settings)
    person_segmenter = PersonSegmenter(settings)
    background_manager = BackgroundManager(settings)
    compositor = InvisibilityCompositor(settings, background_manager)
    invisibility_controller = InvisibilityController(
        settings=settings,
        release_grace_frames=settings.invisibility_release_grace_frames,
    )
    web_streamer = WebStreamer(port=web_port)

    current_view_mode = settings.view_mode
    view_modes_cycle = ["triptych", "composite", "live", "mask", "overlay"]
    current_threshold = settings.segmentation_threshold
    show_diagnostics_active = settings.show_diagnostics and not clean_output
    previous_invis_state = False

    # Transient notification banner management
    notification_msg = ""
    notification_expiry = 0.0

    def set_notification(msg: str, duration_sec: float = 3.0) -> None:
        nonlocal notification_msg, notification_expiry
        notification_msg = msg
        notification_expiry = time.time() + duration_sec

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
        web_streamer.background_manager = background_manager
        web_streamer.start()

        if background_manager.has_background:
            set_notification("Loaded saved background from disk. Ready!")
        else:
            set_notification("STEP OUT OF FRAME & PRESS 'B' TO CAPTURE BACKGROUND", 5.0)

        logger.info("=" * 65)
        logger.info("STAGE 5 & 6 KEYBOARD CONTROLS:")
        logger.info("  [B] Recapture empty background (Auto-Wait verification)")
        logger.info("  [C] Delete & Reset background")
        logger.info("  [I] Manual Invisibility Lock (Fallback / Testing)")
        logger.info("  [D] Toggle Clean OBS Mode (Hide/Show HUD Diagnostics)")
        logger.info("  [V] Cycle View (Triptych -> Composite -> Live -> Mask -> Overlay)")
        logger.info("  [+] / [-] Adjust segmentation threshold")
        logger.info("  [Q] or [ESC] Clean exit")
        logger.info("=" * 65)
        logger.info("VIEWING & OBS INTEGRATION:")
        if not headless:
            logger.info("  A) Desktop Output Window: '%s' (Use for OBS Window Capture)", settings.window_title)
        logger.info("  B) Web Browser Control:   http://localhost:%d", web_port)
        logger.info("=" * 65)

        # Active countdown and auto-wait capture state
        countdown_target_time: Optional[float] = None
        autowait_capture_active: bool = False
        empty_room_streak: int = 0

        if not background_manager.has_background:
            notification_msg = "👉 STEP 1: Step aside and press [B] (or click Capture) to save empty room!"
            notification_expiry = time.time() + 10.0

        if not headless:
            cv2.namedWindow(settings.window_title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(settings.window_title, settings.frame_width, settings.frame_height)
            try:
                cv2.setWindowProperty(settings.window_title, cv2.WND_PROP_TOPMOST, 1)
            except Exception:
                pass

        frame_count = 0
        last_valid_hand_landmarks: List[Sequence[Any]] = []
        while camera.is_opened():
            success, frame = camera.read_frame()

            if not success or frame is None:
                logger.error("Failed to read video frame from camera.")
                if cv2.waitKey(30) in settings.exit_keys:
                    break
                continue

            frame_count += 1

            # --- PROCESS PENDING WEB COMMANDS (from http://localhost:5000) ---
            web_cmds = web_streamer.get_pending_commands()
            for wcmd in web_cmds:
                if wcmd in ("countdown", "b", "capture_countdown"):
                    countdown_target_time = time.time() + 3.2
                    autowait_capture_active = False
                    set_notification("⏳ STEP ASIDE! Capturing background in 3 seconds...", 3.2)
                elif wcmd in ("capture_now", "snap", "capture", "s"):
                    autowait_capture_active = False
                    countdown_target_time = None
                    success_cap = background_manager.capture(frame)
                    invisibility_controller.reset()
                    if success_cap:
                        try:
                            import winsound
                            winsound.Beep(1200, 250)
                        except Exception:
                            pass
                        set_notification("✅ SUCCESS! Background captured! Show PEACE SIGN to disappear!", 5.0)
                elif wcmd in ("autowait_capture", "capture_autowait"):
                    autowait_capture_active = True
                    empty_room_streak = 0
                    set_notification("🚶 STEP COMPLETELY OUT OF VIEW... Waiting for empty room!", 3.0)
                elif wcmd in ("retake", "retake_bg", "r"):
                    background_manager.clear(delete_file=True)
                    invisibility_controller.reset()
                    autowait_capture_active = False
                    countdown_target_time = time.time() + 3.2
                    try:
                        import winsound
                        winsound.Beep(600, 150)
                    except Exception:
                        pass
                    set_notification("⏳ Retaking! Step aside, capturing in 3 seconds...", 3.2)
                elif wcmd in ("clear", "delete", "delete_bg", "reset", "c"):
                    background_manager.clear(delete_file=True)
                    invisibility_controller.reset()
                    autowait_capture_active = False
                    countdown_target_time = None
                    try:
                        import winsound
                        winsound.Beep(600, 150)
                    except Exception:
                        pass
                    set_notification("🗑️ Background deleted! Click 'Capture Background' to save a new one.", 4.0)
                elif wcmd.startswith("threshold:"):
                    try:
                        val = float(wcmd.split(":")[1])
                        current_threshold = max(0.1, min(0.9, val))
                        set_notification(f"AI Sensitivity updated (Threshold: {current_threshold:.2f})", 2.0)
                    except Exception:
                        pass
                elif wcmd in ("invisibility", "i"):
                    toggled = invisibility_controller.toggle_manual(has_background=background_manager.has_background)
                    if toggled:
                        set_notification("👁️ MANUAL INVISIBILITY LOCKED: ON (Press 'I' to release)", 3.0)
                    elif invisibility_controller.is_blocked:
                        set_notification(invisibility_controller.warning_message, 4.0)
                    else:
                        set_notification("👁️ MANUAL INVISIBILITY RELEASED (Gesture Control Active)", 3.0)
                elif wcmd in ("toggle_diagnostics", "d"):
                    show_diagnostics_active = not show_diagnostics_active
                    set_notification(
                        "🧹 OBS CLEAN MODE: " + ("OFF (HUD Visible)" if show_diagnostics_active else "ON (Pure Video)"),
                        2.5,
                    )
                elif wcmd == "view":
                    current_idx = view_modes_cycle.index(current_view_mode)
                    current_view_mode = view_modes_cycle[(current_idx + 1) % len(view_modes_cycle)]
                    set_notification(f"View mode: {current_view_mode.upper()}", 2.0)
                elif wcmd == "threshold_up":
                    current_threshold = min(0.95, current_threshold + 0.05)
                    set_notification(f"Threshold: {current_threshold:.2f}", 2.0)
                elif wcmd == "threshold_down":
                    current_threshold = max(0.05, current_threshold - 0.05)
                    set_notification(f"Threshold: {current_threshold:.2f}", 2.0)

            # 1. Gesture Recognition (Stage 2)
            gesture_res = gesture_detector.process_frame(frame)

            # 2. Person Segmentation (Stage 3)
            seg_res = person_segmenter.segment_frame(
                frame, custom_threshold=current_threshold
            )

            # Determine whether the camera view is currently empty (no person)
            person_pixels = np.count_nonzero(seg_res.binary_mask)
            is_room_empty = (person_pixels < 0.02 * seg_res.binary_mask.size)

            # --- HANDLE AUTOWAIT & COUNTDOWN CAPTURE EXECUTION ---
            if autowait_capture_active:
                if not is_room_empty:
                    empty_room_streak = 0
                    set_notification("🚶 STEP COMPLETELY OUT OF VIEW... Waiting for empty room!", 1.0)
                else:
                    empty_room_streak += 1
                    frames_left = max(0, 12 - empty_room_streak)
                    set_notification(f"📸 Room is empty! Snapping background in {frames_left} frames...", 1.0)
                    if empty_room_streak >= 12:
                        autowait_capture_active = False
                        empty_room_streak = 0
                        success_cap = background_manager.capture(frame)
                        if success_cap:
                            try:
                                import winsound
                                winsound.Beep(1200, 250)
                            except Exception:
                                pass
                            set_notification("✅ CLEAN EMPTY ROOM CAPTURED! Sit back down & show PEACE SIGN!", 6.0)

            elif countdown_target_time is not None:
                remaining_sec = countdown_target_time - time.time()
                if remaining_sec > 0:
                    set_notification(f"⏳ STEP ASIDE! CAPTURING BACKGROUND IN {int(remaining_sec) + 1}...", 1.0)
                else:
                    countdown_target_time = None
                    success_cap = background_manager.capture(frame)
                    invisibility_controller.reset()
                    if success_cap:
                        try:
                            import winsound
                            winsound.Beep(1200, 250)
                        except Exception:
                            pass
                        set_notification("✅ SUCCESS! Background captured! Sit down & show PEACE SIGN (✌️) to disappear!", 6.0)

            # 3. Gesture-Driven Invisibility State Machine (Stage 5)
            ctrl_status = invisibility_controller.update(
                gesture_res,
                has_background=background_manager.has_background,
            )
            should_disappear = ctrl_status.is_invisible
            invis_str = ctrl_status.display_label
            bg_str = "CAPTURED" if background_manager.has_background else "MISSING (Press 'B')"

            # Audio transition chime on state changes
            if should_disappear != previous_invis_state:
                previous_invis_state = should_disappear
                try:
                    import winsound
                    if should_disappear:
                        winsound.Beep(1600, 120)  # High chime: Disappeared
                    else:
                        winsound.Beep(900, 120)   # Lower chime: Reappeared
                except Exception:
                    pass

            # Display controller warning if active
            if ctrl_status.warning_message and not notification_msg:
                set_notification(ctrl_status.warning_message, 2.0)

            # Guarantee complete hand disappearance by fusing MediaPipe hand landmarks into mask
            if gesture_res.hand_landmarks:
                last_valid_hand_landmarks = gesture_res.hand_landmarks
            elif not should_disappear:
                last_valid_hand_landmarks = []

            active_hands = (
                gesture_res.hand_landmarks
                if gesture_res.hand_landmarks
                else (last_valid_hand_landmarks if should_disappear else [])
            )
            if active_hands:
                seg_res.binary_mask = person_segmenter.fuse_hand_landmarks(
                    seg_res.binary_mask,
                    active_hands,
                )

            composite_frame, was_composited = compositor.composite(
                frame,
                seg_res.binary_mask,
                confidence_mask=seg_res.confidence_mask,
                force_invisible=should_disappear,
            )
            # Virtual camera streaming (if enabled)
            if settings.virtual_camera:
                try:
                    import pyvirtualcam
                    if not hasattr(settings, "_virtual_cam"):
                        settings._virtual_cam = pyvirtualcam.Camera(width=1280, height=720, fps=30)
                        logger.info("Initialized virtual camera for OBS streaming.")
                    cam = settings._virtual_cam
                    rgb_frame = composite_frame[:, :, ::-1]
                    cam.send(rgb_frame)
                    cam.sleep_until_next_frame()
                except Exception as exc:
                    logger.warning("Virtual camera streaming failed: %s", exc)

            # Check if active notification banner has expired
            active_notice = notification_msg if time.time() < notification_expiry else ""

            # Update status data for web browser client
            web_streamer.update_status(
                has_background=background_manager.has_background,
                invis_status=invis_str,
                gesture_status=gesture_res.status_text,
                view_mode=current_view_mode,
                notification_msg=active_notice,
                is_room_empty=is_room_empty,
                threshold=current_threshold,
            )

            # 4. Prepare View 1: Live Feed with Hand Skeleton & HUD
            live_feed = (
                gesture_detector.draw_landmarks(frame, gesture_res)
                if show_landmarks
                else frame.copy()
            )

            if show_diagnostics_active:
                live_feed = camera.draw_diagnostics(
                    live_feed,
                    custom_status="Stage 5: Gesture Invisibility",
                    gesture_status=gesture_res.status_text,
                    raw_gesture=gesture_res.raw_gesture,
                    raw_confidence=gesture_res.raw_score,
                    seg_latency_ms=seg_res.inference_time_ms,
                    view_mode=current_view_mode,
                    invis_status=invis_str,
                    bg_status=bg_str,
                    notification_msg=active_notice,
                )

            # 5. Prepare View 2: Grayscale Person Binary Mask
            mask_display = cv2.cvtColor(seg_res.binary_mask, cv2.COLOR_GRAY2BGR)

            # 6. Prepare View 3: Invisibility Composite Frame (Clean for OBS or with HUD if enabled)
            composite_display = composite_frame.copy()
            if show_diagnostics_active and current_view_mode == "composite":
                composite_display = camera.draw_diagnostics(
                    composite_display,
                    custom_status="Stage 5: Gesture Invisibility",
                    gesture_status=gesture_res.status_text,
                    raw_gesture=gesture_res.raw_gesture,
                    raw_confidence=gesture_res.raw_score,
                    seg_latency_ms=seg_res.inference_time_ms,
                    view_mode=current_view_mode,
                    invis_status=invis_str,
                    bg_status=bg_str,
                    notification_msg=active_notice,
                )

            # 7. Compose Final Display according to View Mode
            if current_view_mode == "triptych":
                if should_disappear and background_manager.has_background:
                    panel3_title = "3. INVISIBILITY COMPOSITE (ACTIVE: DISAPPEARED)"
                elif not background_manager.has_background:
                    panel3_title = "3. COMPOSITE (Step aside & press 'B' to capture)"
                else:
                    panel3_title = "3. COMPOSITE PREVIEW (Show Peace Sign or 'I')"

                display_frame = person_segmenter.create_triptych(
                    live_feed,
                    seg_res.binary_mask,
                    composite_frame,
                    panel3_title=panel3_title,
                    target_width=1440,
                )
            elif current_view_mode == "composite":
                display_frame = composite_display
            elif current_view_mode == "live":
                display_frame = live_feed
            elif current_view_mode == "mask":
                display_frame = mask_display
            elif current_view_mode == "overlay":
                display_frame = person_segmenter.create_overlay(frame, seg_res.binary_mask)
            else:
                display_frame = live_feed

            # Stream all 3 feeds to browser (http://localhost:5000)
            web_streamer.update_frames(
                live=live_feed,
                mask=seg_res.binary_mask,
                output=composite_frame,
            )

            if not headless:
                cv2.imshow(settings.window_title, display_frame)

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
                    "Live | Frame %d | FPS: %4.1f | Mode: %s | BG: %s | Gesture: %s | Web: http://localhost:%d",
                    frame_count,
                    camera.fps_counter.fps,
                    invis_str,
                    bg_str,
                    gesture_res.status_text,
                    web_port,
                )

            # --- KEYBOARD CONTROLS (from native OpenCV window) ---

            # Exit on Q or ESC
            if key in settings.exit_keys:
                logger.info("Exit key pressed (%s). Stopping pipeline...", chr(key) if key < 128 else "ESC")
                break

            # Capture Empty Background with 3-sec countdown on 'B' or 'b'
            if key in (ord("b"), ord("B")):
                countdown_target_time = time.time() + 3.2
                autowait_capture_active = False
                set_notification("⏳ STEP ASIDE! Capturing background in 3 seconds...", 3.2)

            # Snap Instantly on 'S' or 's'
            if key in (ord("s"), ord("S")):
                autowait_capture_active = False
                countdown_target_time = None
                success_cap = background_manager.capture(frame)
                invisibility_controller.reset()
                if success_cap:
                    try:
                        import winsound
                        winsound.Beep(1200, 250)
                    except Exception:
                        pass
                    set_notification("✅ SUCCESS! Background captured! Show PEACE SIGN to disappear!", 5.0)

            # Retake Empty Background on 'R' or 'r' (clear and immediately start 3s countdown)
            if key in (ord("r"), ord("R")):
                background_manager.clear(delete_file=True)
                invisibility_controller.reset()
                autowait_capture_active = False
                countdown_target_time = time.time() + 3.2
                try:
                    import winsound
                    winsound.Beep(600, 150)
                except Exception:
                    pass
                set_notification("⏳ Retaking! Step aside, capturing in 3 seconds...", 3.2)

            # Clear / Reset Background on 'C' or 'c'
            if key in (ord("c"), ord("C")):
                background_manager.clear(delete_file=True)
                invisibility_controller.reset()
                autowait_capture_active = False
                countdown_target_time = None
                try:
                    import winsound
                    winsound.Beep(600, 150)
                except Exception:
                    pass
                set_notification("🗑️ Background deleted! Press [B] or click 'Capture' to save a new one.", 4.0)

            # Toggle Invisibility Mode on 'I' or 'i' (Manual Lock Override)
            if key in (ord("i"), ord("I")):
                toggled = invisibility_controller.toggle_manual(has_background=background_manager.has_background)
                if toggled:
                    set_notification("👁️ MANUAL INVISIBILITY LOCKED: ON (Press 'I' to release)")
                elif invisibility_controller.is_blocked:
                    set_notification(invisibility_controller.warning_message, 4.0)
                    logger.warning("Manual invisibility rejected: empty background not yet captured.")
                else:
                    set_notification("👁️ MANUAL INVISIBILITY RELEASED (Gesture Control Active)")

            # Toggle Clean Video (OBS Mode / HUD Diagnostics) on 'D' or 'd'
            if key in (ord("d"), ord("D")):
                show_diagnostics_active = not show_diagnostics_active
                logger.info(
                    "Diagnostics overlay toggled: %s",
                    "ENABLED" if show_diagnostics_active else "DISABLED (CLEAN OBS MODE)",
                )
                set_notification(
                    "🧹 OBS CLEAN MODE: " + ("OFF (HUD Visible)" if show_diagnostics_active else "ON (Pure Video)"),
                    2.5,
                )

            # Toggle view mode on 'V' or 'v'
            if key in (ord("v"), ord("V")):
                current_idx = view_modes_cycle.index(current_view_mode)
                current_view_mode = view_modes_cycle[(current_idx + 1) % len(view_modes_cycle)]
                logger.info("View mode switched to: '%s'", current_view_mode.upper())
                set_notification(f"View mode: {current_view_mode.upper()}")

            # Adjust threshold on '+' (or '=') and '-'
            if key in (ord("+"), ord("=")):
                current_threshold = min(0.95, current_threshold + 0.05)
                logger.info("Segmentation threshold increased to: %.2f", current_threshold)
                set_notification(f"Threshold: {current_threshold:.2f}")
            elif key in (ord("-"), ord("_")):
                current_threshold = max(0.05, current_threshold - 0.05)
                logger.info("Segmentation threshold decreased to: %.2f", current_threshold)
                set_notification(f"Threshold: {current_threshold:.2f}")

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
            window_title=args.window_title,
            show_diagnostics=not args.no_diagnostics,
            gesture_model_path=args.model_path,
            gesture_activation_frames=args.activation_frames,
            gesture_deactivation_frames=args.deactivation_frames,
            invisibility_release_grace_frames=args.grace_frames,
            segmentation_model_path=args.segmentation_model,
            segmentation_threshold=args.threshold,
            view_mode=args.view_mode,
            background_storage_path=args.background_path,
            invisibility_soft_edges=not args.hard_edges,
            invisibility_feather_radius=args.feather_radius,
            virtual_camera=args.virtual_camera,
        )
    except ValueError as val_err:
        logger.error("Invalid configuration parameter: %s", val_err)
        sys.exit(1)

    clean_out = args.clean_output and not args.show_hud
    exit_code = run_pipeline(
        settings,
        show_landmarks=not args.no_landmarks,
        web_port=args.web_port,
        headless=args.headless,
        clean_output=clean_out,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
