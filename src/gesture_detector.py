"""
GestureInvisibility - Gesture Detection and Temporal Smoothing Module
=====================================================================
Integrates Google MediaPipe's Gesture Recognizer Tasks API to detect hand gestures
(specifically the Victory / Peace sign) in real-time video frames.

Key Features:
- Official MediaPipe Gesture Recognizer Tasks API running in VIDEO mode.
- Model provenance verification with automated fallback download.
- Dual-threshold hysteresis temporal smoother to filter frame-to-frame noise.
- Native OpenCV hand landmark and skeleton visualization.
- Separation of raw inference predictions and confirmed application state.
"""

from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import time
from typing import Any, List, Optional, Sequence, Tuple
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

from config.settings import CameraSettings

logger = logging.getLogger("GestureDetector")

# Official Google Cloud repository URL for the MediaPipe Gesture Recognizer task bundle
OFFICIAL_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/1/gesture_recognizer.task"
)

# Standard MediaPipe Hand Landmark Connections (21 landmarks)
# 0: Wrist
# 1-4: Thumb | 5-8: Index | 9-12: Middle | 13-16: Ring | 17-20: Pinky
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),           # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),           # Index finger
    (5, 9), (9, 10), (10, 11), (11, 12),     # Middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (0, 17),                                   # Palm base
)


@dataclass
class GestureDetectionResult:
    """Encapsulates the raw and temporally smoothed gesture recognition output for a frame.

    Attributes:
        raw_gesture: Most confident gesture name for the frame (e.g., 'Victory', 'None').
        raw_score: Confidence score of raw prediction (0.0 to 1.0).
        is_confirmed: Hysteresis-smoothed state (True if Victory gesture is active).
        status_text: Display string: 'PEACE SIGN DETECTED' or 'NO GESTURE'.
        hand_landmarks: Normalized landmarks for all detected hands.
        handedness: Handedness label (e.g. 'Right', 'Left') if detected.
        consecutive_positive: Current consecutive frames of confirmed gesture.
        consecutive_negative: Current consecutive frames of gesture absence.
    """

    raw_gesture: str = "None"
    raw_score: float = 0.0
    is_confirmed: bool = False
    status_text: str = "NO GESTURE"
    hand_landmarks: List[Sequence[Any]] = field(default_factory=list)
    handedness: str = "None"
    consecutive_positive: int = 0
    consecutive_negative: int = 0


class GestureSmoother:
    """Applies a dual-threshold hysteresis state machine to gesture detections.

    AIML Context:
        In real-time computer vision, single-frame predictions from neural networks
        are subject to sensor noise, motion blur, and edge-case hand orientations.
        Without smoothing, the application would rapidly flicker between states.

        Hysteresis solves this by decoupling activation and deactivation thresholds:
        - Activation requires N consecutive positive detections (filters accidental triggers).
        - Deactivation requires M consecutive negative frames (tolerates brief dropouts).
    """

    def __init__(
        self,
        activation_threshold: int = 3,
        deactivation_threshold: int = 5,
        target_gesture: str = "Victory",
        min_confidence: float = 0.5,
    ) -> None:
        """Initialize GestureSmoother.

        Args:
            activation_threshold: Consecutive frames required to activate.
            deactivation_threshold: Consecutive frames required to deactivate.
            target_gesture: Expected gesture category name (default 'Victory').
            min_confidence: Minimum prediction score required to count as positive.
        """
        self.activation_threshold = max(1, activation_threshold)
        self.deactivation_threshold = max(1, deactivation_threshold)
        self.target_gesture = target_gesture
        self.min_confidence = min_confidence

        self._is_active: bool = False
        self._positive_streak: int = 0
        self._negative_streak: int = 0

    @property
    def is_active(self) -> bool:
        """Current smoothed state."""
        return self._is_active

    @property
    def positive_streak(self) -> int:
        return self._positive_streak

    @property
    def negative_streak(self) -> int:
        return self._negative_streak

    def update(self, detected_gesture: str, confidence: float) -> Tuple[bool, str]:
        """Update smoother state with a new frame prediction.

        Args:
            detected_gesture: Gesture category predicted by MediaPipe.
            confidence: Associated confidence score.

        Returns:
            Tuple of (is_confirmed, status_text).
        """
        is_positive = (
            detected_gesture == self.target_gesture
            and confidence >= self.min_confidence
        )

        if is_positive:
            self._positive_streak += 1
            self._negative_streak = 0
            if not self._is_active and self._positive_streak >= self.activation_threshold:
                self._is_active = True
                logger.info("Gesture confirmed: PEACE SIGN DETECTED (streak: %d)", self._positive_streak)
        else:
            self._negative_streak += 1
            self._positive_streak = 0
            if self._is_active and self._negative_streak >= self.deactivation_threshold:
                self._is_active = False
                logger.info("Gesture lost: NO GESTURE (absence streak: %d)", self._negative_streak)

        status_text = "PEACE SIGN DETECTED" if self._is_active else "NO GESTURE"
        return self._is_active, status_text

    def reset(self) -> None:
        """Reset streaks and state to default inactive."""
        self._is_active = False
        self._positive_streak = 0
        self._negative_streak = 0


def ensure_model_asset(model_path: str) -> Path:
    """Verify that the MediaPipe gesture recognizer model exists or download it.

    Args:
        model_path: Target filesystem path for gesture_recognizer.task.

    Returns:
        Resolved Path object pointing to verified model file.

    Raises:
        RuntimeError: If download fails or downloaded file is corrupt/empty.
    """
    path = Path(model_path).resolve()
    if path.is_file() and path.stat().st_size > 1_000_000:
        return path

    logger.info("MediaPipe model not found at %s. Downloading official model...", path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        urllib.request.urlretrieve(OFFICIAL_MODEL_URL, str(path))
        size = path.stat().st_size
        logger.info("Successfully downloaded gesture_recognizer.task (%d bytes).", size)
        if size < 1_000_000:
            raise RuntimeError(f"Downloaded model file is unexpectedly small ({size} bytes).")
        return path
    except Exception as exc:
        if path.exists():
            path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download MediaPipe gesture recognizer model from {OFFICIAL_MODEL_URL}: {exc}"
        ) from exc


class GestureDetector:
    """Manages MediaPipe Gesture Recognizer lifecycle, frame inference, and visualization."""

    def __init__(self, settings: CameraSettings) -> None:
        """Initialize GestureDetector with configuration settings.

        Args:
            settings: CameraSettings instance.
        """
        self.settings = settings
        self.model_path = ensure_model_asset(settings.gesture_model_path)
        self.recognizer: Optional[vision.GestureRecognizer] = None
        self.smoother = GestureSmoother(
            activation_threshold=settings.gesture_activation_frames,
            deactivation_threshold=settings.gesture_deactivation_frames,
            target_gesture=settings.target_gesture,
            min_confidence=settings.min_hand_detection_confidence,
        )
        self._last_timestamp_ms: int = -1

    def open(self) -> bool:
        """Instantiate MediaPipe Gesture Recognizer in VIDEO mode.

        Returns:
            True if initialized successfully, False otherwise.
        """
        try:
            logger.info("Initializing MediaPipe Gesture Recognizer from %s...", self.model_path)
            base_options = python.BaseOptions(model_asset_path=str(self.model_path))
            options = vision.GestureRecognizerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=self.settings.min_hand_detection_confidence,
                min_hand_presence_confidence=self.settings.min_hand_presence_confidence,
                min_tracking_confidence=self.settings.min_tracking_confidence,
            )
            self.recognizer = vision.GestureRecognizer.create_from_options(options)
            logger.info("MediaPipe Gesture Recognizer initialized successfully.")
            return True
        except Exception as exc:
            logger.error("Failed to initialize MediaPipe Gesture Recognizer: %s", exc)
            self.recognizer = None
            return False

    def is_opened(self) -> bool:
        """Check if recognizer is active."""
        return self.recognizer is not None

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> GestureDetectionResult:
        """Run gesture recognition on a single BGR OpenCV frame.

        Args:
            frame: Input frame in BGR format (numpy.ndarray).
            timestamp_ms: Monotonically increasing timestamp in milliseconds.

        Returns:
            GestureDetectionResult containing raw and smoothed detections.
        """
        if self.recognizer is None:
            logger.warning("process_frame called before GestureDetector was opened.")
            return GestureDetectionResult()

        if frame is None or frame.size == 0:
            return GestureDetectionResult()

        # Enforce strictly monotonic timestamp for MediaPipe VIDEO mode
        if timestamp_ms is None:
            now_ms = int(time.time() * 1000)
            timestamp_ms = max(now_ms, self._last_timestamp_ms + 1)
        elif timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        # MediaPipe requires RGB format
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        try:
            inference_result = self.recognizer.recognize_for_video(mp_image, timestamp_ms)
        except Exception as exc:
            logger.error("Inference error during gesture recognition: %s", exc)
            return GestureDetectionResult()

        raw_gesture = "None"
        raw_score = 0.0
        handedness_label = "None"
        hand_landmarks = []

        if inference_result and inference_result.gestures:
            # First hand detected
            if len(inference_result.gestures) > 0 and len(inference_result.gestures[0]) > 0:
                top_category = inference_result.gestures[0][0]
                raw_gesture = top_category.category_name
                raw_score = float(top_category.score)

            if inference_result.handedness and len(inference_result.handedness) > 0:
                handedness_label = inference_result.handedness[0][0].category_name

            if inference_result.hand_landmarks:
                hand_landmarks = inference_result.hand_landmarks

        # Apply temporal hysteresis smoothing
        is_confirmed, status_text = self.smoother.update(raw_gesture, raw_score)

        return GestureDetectionResult(
            raw_gesture=raw_gesture,
            raw_score=raw_score,
            is_confirmed=is_confirmed,
            status_text=status_text,
            hand_landmarks=hand_landmarks,
            handedness=handedness_label,
            consecutive_positive=self.smoother.positive_streak,
            consecutive_negative=self.smoother.negative_streak,
        )

    def draw_landmarks(
        self,
        frame: np.ndarray,
        result: GestureDetectionResult,
    ) -> np.ndarray:
        """Render hand landmarks and skeleton connections on a copy of the frame.

        Args:
            frame: Input BGR frame.
            result: GestureDetectionResult containing detected hand landmarks.

        Returns:
            Annotated frame with hand skeleton and landmark keypoints.
        """
        if not result.hand_landmarks:
            return frame

        annotated = frame.copy()
        h, w = annotated.shape[:2]

        # Landmark color: Bright Green if gesture confirmed, Cyan otherwise
        point_color = (0, 255, 0) if result.is_confirmed else (255, 255, 0)
        line_color = (0, 200, 0) if result.is_confirmed else (200, 200, 200)

        for hand in result.hand_landmarks:
            pixel_points = []
            for lm in hand:
                px = int(lm.x * w)
                py = int(lm.y * h)
                pixel_points.append((px, py))

            # Draw skeleton connections
            for start_idx, end_idx in HAND_CONNECTIONS:
                if start_idx < len(pixel_points) and end_idx < len(pixel_points):
                    cv2.line(
                        annotated,
                        pixel_points[start_idx],
                        pixel_points[end_idx],
                        line_color,
                        2,
                        cv2.LINE_AA,
                    )

            # Draw keypoint dots
            for idx, pt in enumerate(pixel_points):
                # Enlarge index (8) and middle (12) fingertips for Peace sign emphasis
                radius = 6 if idx in (8, 12) else 4
                cv2.circle(annotated, pt, radius, point_color, -1, cv2.LINE_AA)
                cv2.circle(annotated, pt, radius + 1, (0, 0, 0), 1, cv2.LINE_AA)

        return annotated

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self.recognizer is not None:
            logger.info("Closing MediaPipe Gesture Recognizer...")
            try:
                self.recognizer.close()
            except Exception as exc:
                logger.error("Error closing recognizer: %s", exc)
            self.recognizer = None

    def __enter__(self) -> "GestureDetector":
        """Context manager entry."""
        if not self.open():
            raise RuntimeError("Failed to initialize GestureDetector.")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.close()
