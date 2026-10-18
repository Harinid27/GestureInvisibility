"""
GestureInvisibility - Camera Management Module
==============================================
Provides robust webcam capture, frame acquisition, diagnostic overlays,
and safe resource cleanup for computer vision workflows.

Key Features:
- Platform-optimized backend selection (DirectShow on Windows for low latency).
- Accurate real-time FPS estimation with moving average smoothing.
- High-contrast visual diagnostic overlays (FPS, resolution, controls).
- Context manager protocol (__enter__ / __exit__) for guaranteed resource release.
"""

from collections import deque
import logging
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from config.settings import CameraSettings

# Configure logging for informative terminal feedback
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("CameraManager")


class FPSCounter:
    """Calculates instantaneous and smoothed frames-per-second (FPS).

    AIML Context:
        Tracking real-time FPS is critical in computer vision pipelines.
        Future stages (MediaPipe hand tracking, person segmentation) add
        computational overhead. Maintaining a reliable FPS counter allows us
        to benchmark latency and identify frame-drop bottlenecks early.
    """

    def __init__(self, window_size: int = 30) -> None:
        """Initialize FPSCounter.

        Args:
            window_size: Number of recent frame durations to average.
        """
        self._window_size = window_size
        self._frame_times: deque[float] = deque(maxlen=window_size)
        self._last_timestamp: Optional[float] = None
        self._current_fps: float = 0.0

    def tick(self) -> float:
        """Record a newly processed frame and update the smoothed FPS.

        Returns:
            Current smoothed FPS value.
        """
        now = time.perf_counter()
        if self._last_timestamp is not None:
            delta = now - self._last_timestamp
            if delta > 0.0:
                self._frame_times.append(delta)
                avg_delta = sum(self._frame_times) / len(self._frame_times)
                self._current_fps = 1.0 / avg_delta if avg_delta > 0 else 0.0
        self._last_timestamp = now
        return self._current_fps

    @property
    def fps(self) -> float:
        """Get the most recently computed FPS."""
        return self._current_fps

    def reset(self) -> None:
        """Reset history."""
        self._frame_times.clear()
        self._last_timestamp = None
        self._current_fps = 0.0


class CameraManager:
    """Manages OpenCV webcam initialization, frame acquisition, and cleanup."""

    def __init__(self, settings: CameraSettings) -> None:
        """Initialize CameraManager with configuration settings.

        Args:
            settings: Instance of CameraSettings containing resolution, index, etc.
        """
        self.settings = settings
        self.cap: Optional[cv2.VideoCapture] = None
        self.actual_width: int = 0
        self.actual_height: int = 0
        self.fps_counter = FPSCounter()

    def open(self) -> bool:
        """Open and configure the video capture device.

        Attempts Windows DirectShow (cv2.CAP_DSHOW) first for rapid initialization
        and robust hardware access, falling back to cv2.CAP_ANY if unavailable.

        Returns:
            True if camera opened successfully, False otherwise.
        """
        camera_idx = self.settings.camera_index
        logger.info("Attempting to open camera index %d...", camera_idx)

        # On Windows, DirectShow is typically faster to open and avoids MSMF hangs
        if sys.platform.startswith("win"):
            logger.info("Using DirectShow backend (cv2.CAP_DSHOW) on Windows.")
            self.cap = cv2.VideoCapture(camera_idx, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(camera_idx)

        # Fallback to default backend if DirectShow fails to open
        if self.cap is None or not self.cap.isOpened():
            logger.warning(
                "DirectShow backend failed or returned unopened device. Falling back to cv2.CAP_ANY."
            )
            self.cap = cv2.VideoCapture(camera_idx, cv2.CAP_ANY)

        if not self.cap.isOpened():
            logger.error(
                "Failed to open camera index %d. "
                "Verify that your webcam is plugged in, drivers are installed, "
                "and no other application (e.g., Zoom, Teams, Chrome) is locking it.",
                camera_idx,
            )
            return False

        # Request user-specified resolution and framerate
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.frame_height)
        self.cap.set(cv2.CAP_PROP_FPS, self.settings.target_fps)

        # Read back actual hardware-negotiated properties
        self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)

        logger.info(
            "Camera opened successfully! Negotiated format: %dx%d @ ~%.1f FPS",
            self.actual_width,
            self.actual_height,
            actual_fps if actual_fps > 0 else self.settings.target_fps,
        )
        return True

    def is_opened(self) -> bool:
        """Check if camera device is currently open and active."""
        return self.cap is not None and self.cap.isOpened()

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a single frame from the camera stream.

        Returns:
            Tuple of (success_flag, frame_array_or_None).
        """
        if not self.is_opened():
            logger.error("read_frame called but camera is not open.")
            return False, None

        ret, frame = self.cap.read()
        if not ret or frame is None or frame.size == 0:
            logger.warning("Frame read failed or returned an empty image.")
            return False, None

        self.fps_counter.tick()
        return True, frame

    def draw_diagnostics(
        self,
        frame: np.ndarray,
        custom_status: str = "Stage 5: Gesture Invisibility",
        gesture_status: str = "NO GESTURE",
        raw_gesture: str = "None",
        raw_confidence: float = 0.0,
        seg_latency_ms: float = 0.0,
        view_mode: str = "triptych",
        invis_status: str = "VISIBLE",
        bg_status: str = "MISSING",
        notification_msg: str = "",
    ) -> np.ndarray:
        """Render informative diagnostic text, gesture status, segmentation stats, and invisibility state.

        Args:
            frame: Raw BGR input frame (numpy.ndarray).
            custom_status: Short string indicating the pipeline stage.
            gesture_status: Current confirmed status ('PEACE SIGN DETECTED' or 'NO GESTURE').
            raw_gesture: Raw classification label from MediaPipe.
            raw_confidence: Confidence score of raw prediction.
            seg_latency_ms: Latency of person segmentation inference in milliseconds.
            view_mode: Current active view mode ('triptych', 'live', 'mask', 'overlay', 'composite').
            invis_status: Current invisibility mode ('VISIBLE' or 'INVISIBLE').
            bg_status: Status of empty background ('CAPTURED' or 'MISSING').
            notification_msg: Optional brief notice banner (e.g. 'Background Captured!').

        Returns:
            Frame with diagnostic overlay and status banners rendered.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        fps = self.fps_counter.fps
        is_invisible = "INVISIBLE" in invis_status
        is_blocked = "BLOCKED" in invis_status
        is_peace_active = (gesture_status == "PEACE SIGN DETECTED")

        # 1. Top-Center Prominent Status Banner
        if is_invisible:
            banner_text = f"[ {invis_status} ]"
            badge_bg_color = (120, 80, 0)      # Rich teal/cyan badge
            badge_border_color = (255, 200, 0) # Bright cyan border
            banner_text_color = (255, 255, 255)
        elif is_blocked:
            banner_text = "[ INVISIBILITY BLOCKED: CAPTURE BG (PRESS 'B') ]"
            badge_bg_color = (0, 40, 140)      # Amber / warning badge
            badge_border_color = (0, 140, 255) # Bright orange border
            banner_text_color = (255, 255, 255)
        elif is_peace_active:
            banner_text = "[ PEACE SIGN DETECTED ]"
            badge_bg_color = (0, 100, 0)
            badge_border_color = (0, 255, 0)
            banner_text_color = (255, 255, 255)
        else:
            banner_text = "[ VISIBLE MODE ]"
            badge_bg_color = (30, 30, 30)
            badge_border_color = (80, 80, 80)
            banner_text_color = (180, 180, 180)

        font = cv2.FONT_HERSHEY_SIMPLEX
        banner_scale = 0.85
        banner_thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(banner_text, font, banner_scale, banner_thickness)
        banner_x = max(10, (w - text_w) // 2)
        banner_y = 45

        cv2.rectangle(
            annotated,
            (banner_x - 14, banner_y - text_h - 12),
            (banner_x + text_w + 14, banner_y + baseline + 10),
            badge_bg_color,
            -1,
        )
        cv2.rectangle(
            annotated,
            (banner_x - 14, banner_y - text_h - 12),
            (banner_x + text_w + 14, banner_y + baseline + 10),
            badge_border_color,
            2,
        )
        cv2.putText(
            annotated,
            banner_text,
            (banner_x, banner_y),
            font,
            banner_scale,
            banner_text_color,
            banner_thickness,
            cv2.LINE_AA,
        )

        # Optional Notification Message Bar (below main banner)
        if notification_msg:
            (nw, nh), _ = cv2.getTextSize(notification_msg, font, 0.55, 1)
            nx = max(10, (w - nw) // 2)
            ny = banner_y + baseline + 32
            cv2.rectangle(annotated, (nx - 10, ny - nh - 6), (nx + nw + 10, ny + 6), (0, 50, 120), -1)
            cv2.rectangle(annotated, (nx - 10, ny - nh - 6), (nx + nw + 10, ny + 6), (0, 180, 255), 1)
            cv2.putText(annotated, notification_msg, (nx, ny), font, 0.55, (0, 220, 255), 1, cv2.LINE_AA)

        # 2. Top-Left HUD Info Box
        diagnostics = [
            f"App: {self.settings.window_title}",
            f"Stage: {custom_status}",
            f"Mode: {invis_status} [Press 'I' to toggle]",
            f"Background: {bg_status} [Press 'B' to cap]",
            f"Gesture: {gesture_status}",
            f"Seg Latency: {seg_latency_ms:4.1f} ms",
            f"FPS: {fps:5.1f} | Res: {w}x{h}",
            f"View: {view_mode.upper()} [Press 'V' to cycle]",
            "Controls: [B] Recapture | [C] Reset | [V] View | [Q] Exit",
        ]

        box_width = 410
        box_height = 20 + len(diagnostics) * 23
        overlay = annotated.copy()
        cv2.rectangle(
            overlay,
            (10, 10),
            (10 + box_width, 10 + box_height),
            (20, 20, 20),
            thickness=-1,
        )
        cv2.addWeighted(overlay, 0.70, annotated, 0.30, 0, annotated)

        font_scale = 0.48
        thickness = 1
        y_offset = 30

        for idx, line in enumerate(diagnostics):
            color = (220, 220, 220)
            if idx == 0:
                color = (0, 255, 0)
            elif "Mode:" in line:
                color = (0, 255, 255) if is_invisible else (200, 200, 200)
            elif "Background:" in line:
                color = (0, 255, 0) if "CAPTURED" in bg_status else (0, 100, 255)
            elif "Gesture:" in line:
                color = (0, 255, 0) if is_peace_active else (0, 180, 255)
            elif "Controls:" in line:
                color = (0, 220, 255)

            cv2.putText(
                annotated,
                line,
                (20, y_offset + (idx * 22)),
                font,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )

        return annotated

    def release(self) -> None:
        """Safely release the camera hardware and destroy preview windows."""
        if self.cap is not None:
            logger.info("Releasing camera capture device...")
            try:
                self.cap.release()
            except Exception as e:
                logger.error("Error while releasing camera: %s", e)
            self.cap = None

        logger.info("Closing all OpenCV GUI windows...")
        try:
            cv2.destroyAllWindows()
        except Exception as e:
            logger.error("Error destroying windows: %s", e)

    def __enter__(self) -> "CameraManager":
        """Context manager entry."""
        if not self.open():
            raise RuntimeError(
                f"Failed to open webcam (index {self.settings.camera_index})."
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit guaranteeing hardware cleanup."""
        self.release()
