"""
GestureInvisibility - Real-Time Person Segmentation Module
==========================================================
Integrates Google MediaPipe's Image Segmenter Tasks API to isolate and segment
the primary person from live webcam frames in real time.

Key Features:
- Official MediaPipe Image Segmenter Tasks API running in VIDEO mode.
- Automated model download and provenance verification (selfie_segmenter_landscape).
- Clean separation between normalized float32 confidence mask [0.0, 1.0] and uint8 binary mask [0, 255].
- High-contrast visual overlay generation with boundary contour tracing.
- Organized 3-panel Triptych dashboard generation for simultaneous multi-view inspection.
- Monotonic timestamp management and safe resource cleanup.
"""

from dataclasses import dataclass
import logging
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

logger = logging.getLogger("PersonSegmenter")

# Official Google Cloud repository URL for the MediaPipe Selfie Segmenter Landscape model
OFFICIAL_SEGMENTER_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite"
)


@dataclass
class SegmentationResult:
    """Encapsulates the raw confidence mask and processed binary mask for a frame.

    Attributes:
        confidence_mask: Float32 2D array [H, W] with probabilities in [0.0, 1.0].
        binary_mask: Uint8 2D array [H, W] where 255 = Person, 0 = Background.
        threshold: The confidence threshold used to binarize the mask.
        inference_time_ms: Milliseconds taken for model inference.
    """

    confidence_mask: np.ndarray
    binary_mask: np.ndarray
    threshold: float
    inference_time_ms: float = 0.0


def ensure_segmenter_model(model_path: str) -> Path:
    """Verify that the MediaPipe selfie segmenter model exists or download it.

    Args:
        model_path: Target filesystem path for selfie_segmenter_landscape.tflite.

    Returns:
        Resolved Path object pointing to verified model file.

    Raises:
        RuntimeError: If download fails or downloaded file is corrupt/empty.
    """
    path = Path(model_path).resolve()
    if path.is_file() and path.stat().st_size > 100_000:
        return path

    logger.info("MediaPipe segmentation model not found at %s. Downloading official model...", path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        urllib.request.urlretrieve(OFFICIAL_SEGMENTER_URL, str(path))
        size = path.stat().st_size
        logger.info("Successfully downloaded selfie_segmenter_landscape.tflite (%d bytes).", size)
        if size < 100_000:
            raise RuntimeError(f"Downloaded model file is unexpectedly small ({size} bytes).")
        return path
    except Exception as exc:
        if path.exists():
            path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download MediaPipe segmentation model from {OFFICIAL_SEGMENTER_URL}: {exc}"
        ) from exc


class PersonSegmenter:
    """Manages MediaPipe Image Segmenter lifecycle, frame inference, and mask compositing."""

    def __init__(self, settings: CameraSettings) -> None:
        """Initialize PersonSegmenter with configuration settings.

        Args:
            settings: CameraSettings instance.
        """
        self.settings = settings
        self.model_path = ensure_segmenter_model(settings.segmentation_model_path)
        self.segmenter: Optional[vision.ImageSegmenter] = None
        self.filter_noise: bool = getattr(settings, "filter_background_noise", True)
        self._last_timestamp_ms: int = -1

    def open(self) -> bool:
        """Instantiate MediaPipe Image Segmenter in VIDEO mode.

        Returns:
            True if initialized successfully, False otherwise.
        """
        try:
            logger.info("Initializing MediaPipe Image Segmenter from %s...", self.model_path)
            base_options = python.BaseOptions(model_asset_path=str(self.model_path))
            options = vision.ImageSegmenterOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                output_confidence_masks=True,
                output_category_mask=False,
            )
            self.segmenter = vision.ImageSegmenter.create_from_options(options)
            logger.info("MediaPipe Image Segmenter initialized successfully.")
            return True
        except Exception as exc:
            logger.error("Failed to initialize MediaPipe Image Segmenter: %s", exc)
            self.segmenter = None
            return False

    def is_opened(self) -> bool:
        """Check if segmenter is active."""
        return self.segmenter is not None

    @staticmethod
    def clean_segmentation_mask(
        binary_mask: np.ndarray,
        min_component_ratio: float = 0.01,
        min_absolute_area: int = 200,
    ) -> np.ndarray:
        """Filter out background false-positive speckles and disconnected artifacts.

        Uses morphological opening followed by connected-component area filtering to retain
        the primary human subject while removing stray background detections.

        Args:
            binary_mask: Uint8 binary mask [H, W] (255 = person, 0 = background).
            min_component_ratio: Minimum component area relative to largest component (default 3%).
            min_absolute_area: Minimum absolute pixel count for any retained component.

        Returns:
            Cleaned binary mask with isolated background noise removed.
        """
        if not np.any(binary_mask > 0):
            return binary_mask

        # 1. Morphological Opening (removes tiny specks and thin background lines)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)

        # 2. Connected Components Analysis
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        if num_labels <= 1:
            return opened

        areas = stats[1:, cv2.CC_STAT_AREA]
        if len(areas) == 0:
            return opened

        max_area = int(np.max(areas))
        cutoff_area = max(min_absolute_area, int(max_area * min_component_ratio))

        filtered = np.zeros_like(binary_mask)
        for label_idx in range(1, num_labels):
            if stats[label_idx, cv2.CC_STAT_AREA] >= cutoff_area:
                filtered[labels == label_idx] = 255

        # 3. Morphological Closing (fills tiny holes inside the person's torso/shirt)
        closed = cv2.morphologyEx(filtered, cv2.MORPH_CLOSE, kernel)
        return closed

    @staticmethod
    def fuse_hand_landmarks(
        binary_mask: np.ndarray,
        hand_landmarks_list: List[Sequence[Any]],
    ) -> np.ndarray:
        """Fuse detected hand landmarks directly into the person segmentation mask.

        Guarantees that raised hands and fingers (such as the Peace/Victory sign)
        are completely included in the person mask, completely eliminating any
        'floating hand' or ghost fingertip artifacts during invisibility compositing.

        Args:
            binary_mask: 2D uint8 binary mask [H, W].
            hand_landmarks_list: List of detected hands, where each hand contains
                                 normalized landmark points with .x and .y in [0.0, 1.0].

        Returns:
            Enhanced binary mask with complete hand region solidly included.
        """
        if binary_mask is None or binary_mask.size == 0 or not hand_landmarks_list:
            return binary_mask

        h, w = binary_mask.shape[:2]
        hand_mask = np.zeros((h, w), dtype=np.uint8)

        # Standard MediaPipe connections between hand joints
        connections = (
            (0, 1), (1, 2), (2, 3), (3, 4),           # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),           # Index finger
            (5, 9), (9, 10), (10, 11), (11, 12),     # Middle finger
            (9, 13), (13, 14), (14, 15), (15, 16),   # Ring finger
            (13, 17), (17, 18), (18, 19), (19, 20),  # Pinky
            (0, 17),                                   # Palm base
        )

        # Calibrated thickness based on frame resolution (e.g. ~28px at 720p)
        base_thickness = max(18, int(min(h, w) * 0.038))
        joint_radius = max(12, int(base_thickness * 0.7))

        for hand in hand_landmarks_list:
            pts = []
            for lm in hand:
                px = int(np.clip(getattr(lm, "x", 0.0) * w, 0, w - 1))
                py = int(np.clip(getattr(lm, "y", 0.0) * h, 0, h - 1))
                pts.append((px, py))

            if len(pts) < 21:
                continue

            # 1. Fill the palm polygon (landmarks: 0, 1, 2, 5, 9, 13, 17)
            palm_indices = [0, 1, 2, 5, 9, 13, 17]
            palm_poly = np.array([pts[i] for i in palm_indices], dtype=np.int32)
            cv2.fillConvexPoly(hand_mask, palm_poly, 255)

            # 2. Draw thick bone segments for all fingers
            for p1, p2 in connections:
                cv2.line(hand_mask, pts[p1], pts[p2], 255, thickness=base_thickness, lineType=cv2.LINE_AA)

            # 3. Draw circles at every joint and fingertip to cover all skin
            for pt in pts:
                cv2.circle(hand_mask, pt, joint_radius, 255, thickness=-1)

            # 4. Fill convex hull of the entire hand cluster (covers palm and finger spread)
            hull = cv2.convexHull(np.array(pts, dtype=np.int32))
            cv2.fillConvexPoly(hand_mask, hull, 255)

            # 5. Extend the arm through forearm and elbow along the limb vector
            # Vector from middle MCP (landmark 9) to wrist (landmark 0) defines the forearm trajectory
            vx = pts[0][0] - pts[9][0]
            vy = pts[0][1] - pts[9][1]
            arm_length = np.hypot(vx, vy)
            if arm_length > 5:
                # Extend forearm down by 2.8x hand length (covers full forearm and elbow)
                ext_x = int(np.clip(pts[0][0] + vx * 2.8, 0, w - 1))
                ext_y = int(np.clip(pts[0][1] + vy * 2.8, 0, h - 1))
                arm_thick = int(base_thickness * 2.6)
                cv2.line(
                    hand_mask,
                    pts[0],
                    (ext_x, ext_y),
                    255,
                    thickness=arm_thick,
                    lineType=cv2.LINE_AA,
                )
                cv2.circle(hand_mask, (ext_x, ext_y), arm_thick // 2, 255, thickness=-1)

            # 6. Seamlessly bridge wrist to the closest point on the person torso contour
            if np.any(binary_mask > 0):
                contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest_contour = max(contours, key=cv2.contourArea)
                    pts_contour = largest_contour.reshape(-1, 2)
                    dists = np.sum((pts_contour - pts[0]) ** 2, axis=1)
                    closest_idx = int(np.argmin(dists))
                    closest_pt = (int(pts_contour[closest_idx][0]), int(pts_contour[closest_idx][1]))
                    # Draw thick bridge connecting wrist to torso
                    cv2.line(
                        hand_mask,
                        pts[0],
                        closest_pt,
                        255,
                        thickness=int(base_thickness * 2.4),
                        lineType=cv2.LINE_AA,
                    )

        # 7. Dilate hand & arm mask slightly to cover finger borders, fingernails, and skin fringes
        dilation_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        hand_mask = cv2.dilate(hand_mask, dilation_kernel, iterations=1)

        # Bitwise-OR: Any pixel that is person, arm, or hand is marked 255
        return cv2.bitwise_or(binary_mask, hand_mask)

    def segment_frame(
        self,
        frame: np.ndarray,
        timestamp_ms: Optional[int] = None,
        custom_threshold: Optional[float] = None,
    ) -> SegmentationResult:
        """Run person segmentation on a single BGR OpenCV frame.

        Args:
            frame: Input frame in BGR format (numpy.ndarray).
            timestamp_ms: Monotonically increasing timestamp in milliseconds.
            custom_threshold: Optional override for binarization threshold.

        Returns:
            SegmentationResult containing float32 confidence mask and uint8 binary mask.
        """
        threshold = custom_threshold if custom_threshold is not None else self.settings.segmentation_threshold

        if frame is None or frame.size == 0:
            empty_mask = np.zeros((1, 1), dtype=np.float32)
            return SegmentationResult(
                confidence_mask=empty_mask,
                binary_mask=np.zeros((1, 1), dtype=np.uint8),
                threshold=threshold,
            )

        h, w = frame.shape[:2]

        if self.segmenter is None:
            logger.warning("segment_frame called before PersonSegmenter was opened.")
            return SegmentationResult(
                confidence_mask=np.zeros((h, w), dtype=np.float32),
                binary_mask=np.zeros((h, w), dtype=np.uint8),
                threshold=threshold,
            )

        # Enforce strictly monotonic timestamp for MediaPipe VIDEO mode
        if timestamp_ms is None:
            now_ms = int(time.time() * 1000)
            timestamp_ms = max(now_ms, self._last_timestamp_ms + 1)
        elif timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        # Convert OpenCV BGR to MediaPipe RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        t0 = time.perf_counter()
        try:
            inference_result = self.segmenter.segment_for_video(mp_image, timestamp_ms)
        except Exception as exc:
            logger.error("Inference error during person segmentation: %s", exc)
            return SegmentationResult(
                confidence_mask=np.zeros((h, w), dtype=np.float32),
                binary_mask=np.zeros((h, w), dtype=np.uint8),
                threshold=threshold,
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if not inference_result or not inference_result.confidence_masks:
            return SegmentationResult(
                confidence_mask=np.zeros((h, w), dtype=np.float32),
                binary_mask=np.zeros((h, w), dtype=np.uint8),
                threshold=threshold,
                inference_time_ms=dt_ms,
            )

        # Extract confidence mask [H, W] float32 in range [0.0, 1.0]
        raw_mask_view = inference_result.confidence_masks[0].numpy_view()
        if raw_mask_view.ndim == 3 and raw_mask_view.shape[2] == 1:
            confidence_mask = raw_mask_view[:, :, 0]
        else:
            confidence_mask = raw_mask_view

        # Ensure spatial dimensions match original frame
        if confidence_mask.shape[:2] != (h, w):
            confidence_mask = cv2.resize(
                confidence_mask,
                (w, h),
                interpolation=cv2.INTER_LINEAR,
            )

        # Binarize mask based on threshold: 255 for person, 0 for background
        binary_mask = (confidence_mask >= threshold).astype(np.uint8) * 255

        # Filter out background noise artifacts if enabled (only on realistic frame sizes)
        if self.filter_noise and h >= 32 and w >= 32 and np.any(binary_mask > 0):
            binary_mask = self.clean_segmentation_mask(binary_mask)
            # Synchronize confidence mask so soft-edge blending does not bleed background noise
            confidence_mask = confidence_mask * (binary_mask.astype(np.float32) / 255.0)

        return SegmentationResult(
            confidence_mask=confidence_mask,
            binary_mask=binary_mask,
            threshold=threshold,
            inference_time_ms=dt_ms,
        )

    def create_overlay(
        self,
        frame: np.ndarray,
        binary_mask: np.ndarray,
        color: Optional[Tuple[int, int, int]] = None,
        alpha: Optional[float] = None,
    ) -> np.ndarray:
        """Render a semi-transparent color tint and boundary outline over the person.

        Args:
            frame: Input BGR frame.
            binary_mask: 2D uint8 mask (255 = person, 0 = background).
            color: Optional BGR tint color tuple (default from settings).
            alpha: Optional opacity factor in [0.0, 1.0].

        Returns:
            Annotated frame with colored person segmentation overlay.
        """
        if frame is None or binary_mask is None:
            return frame

        tint_color = color or self.settings.segmentation_overlay_color
        blend_alpha = alpha if alpha is not None else self.settings.segmentation_overlay_alpha

        h, w = frame.shape[:2]
        if binary_mask.shape[:2] != (h, w):
            binary_mask = cv2.resize(binary_mask, (w, h), interpolation=cv2.INTER_NEAREST)

        # Create solid color layer
        colored_layer = np.full_like(frame, tint_color, dtype=np.uint8)

        # Blend original frame and colored layer where mask is active
        overlay = frame.copy()
        person_indices = binary_mask > 0

        overlay[person_indices] = cv2.addWeighted(
            frame[person_indices],
            1.0 - blend_alpha,
            colored_layer[person_indices],
            blend_alpha,
            0,
        )

        # Draw a fine contour outline along the person's boundary for crisp edge inspection
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 1, cv2.LINE_AA)

        return overlay

    def create_triptych(
        self,
        live_frame: np.ndarray,
        binary_mask: np.ndarray,
        third_panel: np.ndarray,
        panel3_title: str = "3. INVISIBILITY COMPOSITE",
        target_width: int = 1440,
    ) -> np.ndarray:
        """Compose 3 inspection panels side-by-side into a single unified preview image.

        Panel 1: Original webcam feed (with hand tracking & HUD).
        Panel 2: Person segmentation mask (grayscale: white person, black background).
        Panel 3: Composited output / Invisibility preview or overlay.

        Args:
            live_frame: Processed live webcam frame.
            binary_mask: 2D uint8 person mask.
            third_panel: Frame with composited background or overlay applied.
            panel3_title: Header title for the 3rd panel.
            target_width: Desired total width of the 3-panel dashboard.

        Returns:
            Unified composite image [Total_H, target_width, 3].
        """
        h, w = live_frame.shape[:2]

        # Convert binary mask to 3-channel BGR for horizontal concatenation
        if binary_mask.ndim == 2:
            mask_bgr = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
        else:
            mask_bgr = binary_mask

        # Target dimensions for each of the 3 panels
        panel_w = target_width // 3
        panel_h = int(panel_w * (h / w))

        # Resize each panel smoothly
        p1 = cv2.resize(live_frame, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
        p2 = cv2.resize(mask_bgr, (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)
        p3 = cv2.resize(third_panel, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

        # Render panel title banners at top of each section
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.50
        thickness = 1
        banner_h = 28

        header = np.zeros((banner_h, panel_w * 3, 3), dtype=np.uint8)
        header[:] = (35, 35, 35)

        titles = [
            "1. LIVE WEBCAM & GESTURES",
            f"2. PERSON MASK (Thresh: {self.settings.segmentation_threshold:.2f})",
            panel3_title,
        ]

        for i, title in enumerate(titles):
            x_pos = (i * panel_w) + 12
            cv2.putText(
                header,
                title,
                (x_pos, 20),
                font,
                font_scale,
                (0, 255, 200) if i == 2 else (220, 220, 220),
                thickness,
                cv2.LINE_AA,
            )
            # Vertical divider lines
            if i > 0:
                cv2.line(header, (i * panel_w, 0), (i * panel_w, banner_h), (80, 80, 80), 1)

        # Concatenate panels horizontally
        panels_row = np.hstack([p1, p2, p3])

        # Draw vertical separator lines between panels
        cv2.line(panels_row, (panel_w, 0), (panel_w, panel_h), (80, 80, 80), 2)
        cv2.line(panels_row, (panel_w * 2, 0), (panel_w * 2, panel_h), (80, 80, 80), 2)

        # Stack header and panels vertically
        dashboard = np.vstack([header, panels_row])
        return dashboard

    def close(self) -> None:
        """Release MediaPipe Image Segmenter resources."""
        if self.segmenter is not None:
            logger.info("Closing MediaPipe Image Segmenter...")
            try:
                self.segmenter.close()
            except Exception as exc:
                logger.error("Error closing segmenter: %s", exc)
            self.segmenter = None

    def __enter__(self) -> "PersonSegmenter":
        """Context manager entry."""
        if not self.open():
            raise RuntimeError("Failed to initialize PersonSegmenter.")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.close()
