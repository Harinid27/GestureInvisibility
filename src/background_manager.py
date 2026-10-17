"""
GestureInvisibility - Background Capture & Storage Module
=========================================================
Manages empty background acquisition, local disk persistence, shape verification,
and lifecycle operations for the invisibility compositing pipeline.

Key Design Decisions:
- Rejects corrupt, empty, or non-image arrays defensively.
- Persists captured background to disk (e.g. data/captured_background.jpg)
  so users don't have to step out of frame every time they re-launch the app.
- Dynamically resizes stored background to match current camera resolution if
  the webcam resolution changes between runs.
- Clearly tracks capture state (CAPTURED vs MISSING) to prevent uninitialized
  invisibility activations.
"""

import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from config.settings import CameraSettings

logger = logging.getLogger("BackgroundManager")


class BackgroundManager:
    """Manages acquisition, validation, persistence, and retrieval of empty background frames."""

    def __init__(self, settings: CameraSettings) -> None:
        """Initialize BackgroundManager with configuration settings.

        Args:
            settings: Instance of CameraSettings specifying storage path.
        """
        self.settings = settings
        self.storage_path = Path(settings.background_storage_path).resolve()
        self._background: Optional[np.ndarray] = None
        self._capture_timestamp: Optional[float] = None

        # Attempt to auto-load existing background from disk on startup
        self.load_from_disk()

    @property
    def has_background(self) -> bool:
        """Return True if a valid background frame is loaded in memory."""
        return self._background is not None and self._background.size > 0

    @property
    def status_label(self) -> str:
        """Return human-readable status for HUD and logs."""
        if self.has_background:
            h, w = self._background.shape[:2]
            return f"CAPTURED ({w}x{h})"
        return "MISSING (Press 'B' to capture)"

    def capture(self, frame: np.ndarray) -> bool:
        """Capture and validate an empty background frame from the live stream.

        Args:
            frame: Raw BGR video frame from camera (numpy.ndarray).

        Returns:
            True if capture succeeded and saved to disk, False otherwise.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            logger.error("Rejected background capture: input frame is None or empty.")
            return False

        if frame.ndim != 3 or frame.shape[2] != 3:
            logger.error(
                "Rejected background capture: expected 3-channel BGR image, got shape %s.",
                frame.shape,
            )
            return False

        # Store a defensive deep copy in memory
        self._background = frame.copy()
        h, w = self._background.shape[:2]
        logger.info("Empty background captured in memory (%dx%d). Saving to disk...", w, h)

        # Persist to disk
        try:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            success = cv2.imwrite(str(self.storage_path), self._background)
            if success:
                logger.info("Saved background frame to %s", self.storage_path)
            else:
                logger.warning("cv2.imwrite returned False when saving %s", self.storage_path)
            return True
        except Exception as exc:
            logger.error("Failed to write background image to %s: %s", self.storage_path, exc)
            # Memory capture still valid even if disk write fails
            return True

    def load_from_disk(self) -> bool:
        """Attempt to load a previously captured background image from disk.

        Returns:
            True if image was loaded and valid, False otherwise.
        """
        if not self.storage_path.is_file():
            logger.debug("No stored background found at %s.", self.storage_path)
            return False

        try:
            loaded_img = cv2.imread(str(self.storage_path))
            if loaded_img is not None and loaded_img.size > 0:
                self._background = loaded_img
                h, w = self._background.shape[:2]
                logger.info(
                    "Loaded persistent empty background from %s (%dx%d).",
                    self.storage_path,
                    w,
                    h,
                )
                return True
            else:
                logger.warning("Stored background file %s is corrupt or empty.", self.storage_path)
                return False
        except Exception as exc:
            logger.error("Error reading stored background from %s: %s", self.storage_path, exc)
            return False

    def get_background(self, target_shape: Optional[Tuple[int, int]] = None) -> Optional[np.ndarray]:
        """Retrieve the background image, resizing to match target_shape if specified.

        Args:
            target_shape: Optional (height, width) tuple of the target video frame.

        Returns:
            BGR background frame aligned to target_shape, or None if no background captured.
        """
        if not self.has_background:
            return None

        bg = self._background.copy()
        if target_shape is not None:
            target_h, target_w = target_shape[:2]
            current_h, current_w = bg.shape[:2]
            if (current_h, current_w) != (target_h, target_w):
                logger.debug(
                    "Resizing background from %dx%d to match target %dx%d.",
                    current_w,
                    current_h,
                    target_w,
                    target_h,
                )
                bg = cv2.resize(bg, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        return bg

    def clear(self, delete_file: bool = False) -> None:
        """Clear background from memory, and optionally delete from disk.

        Args:
            delete_file: If True, also deletes the persisted file on disk.
        """
        self._background = None
        if delete_file and self.storage_path.exists():
            try:
                self.storage_path.unlink(missing_ok=True)
                logger.info("Deleted persisted background file %s.", self.storage_path)
            except Exception as exc:
                logger.error("Failed to delete background file %s: %s", self.storage_path, exc)
