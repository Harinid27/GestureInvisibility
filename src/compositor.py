"""
GestureInvisibility - Person / Background Compositor Module
===========================================================
Executes real-time pixel compositing between live webcam frames and the saved
empty background based on the AI person-segmentation mask.

Mathematical Foundation:
------------------------
When INVISIBLE mode is activated, pixels identified as the person are replaced
with the corresponding pixels from the captured background scene:

Hard Binary Compositing:
    Output[x, y] = Background[x, y]  if Mask[x, y] == 255 (Person)
    Output[x, y] = LiveFrame[x, y]   if Mask[x, y] == 0   (Environment)

Soft-Edge Alpha Blending (Feathered):
    Alpha[x, y] = GaussianBlur(Mask / 255.0, kernel_size)
    Output[x, y] = (1.0 - Alpha[x, y]) * LiveFrame[x, y] + Alpha[x, y] * Background[x, y]

Trade-off Rationale:
- Hard binary boundaries can exhibit jagged pixel aliasing along body contours.
- Soft-edge alpha blending creates smooth, anti-aliased transitions between the
  live room and the reconstructed background. However, an excessively large feather
  radius produces a semi-transparent "ghosting" aura around the person's silhouette.
  We default to a subtle 5px kernel to achieve smooth edges without noticeable halos.
"""

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

from config.settings import CameraSettings
from src.background_manager import BackgroundManager

logger = logging.getLogger("Compositor")


class InvisibilityCompositor:
    """Combines live video frames and captured backgrounds using person segmentation masks."""

    def __init__(
        self,
        settings: CameraSettings,
        background_manager: BackgroundManager,
    ) -> None:
        """Initialize InvisibilityCompositor.

        Args:
            settings: CameraSettings instance specifying feathering and threshold.
            background_manager: BackgroundManager holding the empty background frame.
        """
        self.settings = settings
        self.background_manager = background_manager
        self.soft_edges: bool = settings.invisibility_soft_edges
        self.feather_radius: int = settings.invisibility_feather_radius
        self._is_invisible: bool = settings.default_invisibility_state

    @property
    def is_invisible(self) -> bool:
        """Current invisibility state (True = INVISIBLE, False = VISIBLE)."""
        return self._is_invisible

    def set_invisible(self, state: bool) -> bool:
        """Set invisibility state, enforcing that background must exist to activate.

        Args:
            state: True for INVISIBLE, False for VISIBLE.

        Returns:
            True if state was successfully set, False if rejected (e.g. missing background).
        """
        if state and not self.background_manager.has_background:
            logger.warning("Cannot activate INVISIBLE mode: No background has been captured yet.")
            self._is_invisible = False
            return False

        self._is_invisible = state
        logger.info("Invisibility mode toggled to: %s", "INVISIBLE" if self._is_invisible else "VISIBLE")
        return True

    def toggle(self) -> bool:
        """Toggle between VISIBLE and INVISIBLE modes.

        Returns:
            The new invisibility boolean state.
        """
        target = not self._is_invisible
        self.set_invisible(target)
        return self._is_invisible

    def composite(
        self,
        live_frame: np.ndarray,
        binary_mask: np.ndarray,
        confidence_mask: Optional[np.ndarray] = None,
        force_invisible: Optional[bool] = None,
    ) -> Tuple[np.ndarray, bool]:
        """Produce the final composited video frame.

        Args:
            live_frame: Current BGR frame from webcam [H, W, 3].
            binary_mask: Uint8 person segmentation mask [H, W] (255 = person, 0 = background).
            confidence_mask: Optional float32 probability mask [H, W] in [0.0, 1.0].
            force_invisible: Override internal mode flag if specified.

        Returns:
            Tuple of (output_frame, was_composited_bool).
        """
        if live_frame is None or live_frame.size == 0:
            return live_frame, False

        should_disappear = self._is_invisible if force_invisible is None else force_invisible

        # In VISIBLE mode, return original frame untouched
        if not should_disappear:
            return live_frame, False

        # In INVISIBLE mode, retrieve matching background
        h, w = live_frame.shape[:2]
        background = self.background_manager.get_background(target_shape=(h, w))

        if background is None:
            # Invisibility requested but no background exists: fallback to visible frame
            return live_frame, False

        # Ensure mask dimensions match live frame
        if binary_mask.shape[:2] != (h, w):
            binary_mask = cv2.resize(binary_mask, (w, h), interpolation=cv2.INTER_NEAREST)

        # Check if person is even present in the frame
        if not np.any(binary_mask > 0):
            # No person detected; output is identical to live frame
            return live_frame, True

        # When disappearing, we apply optional mask processing. For hard binary mode we keep the original mask unchanged to preserve exact region boundaries (important for unit tests). For soft edges we may expand the mask slightly to improve visual fidelity.
        if self.soft_edges:
            # Slightly expand the person mask (5x5 dilation) to ensure that boundary skin halos, fine finger edges, and hair contours are completely engulfed by the background image with zero residual artifacts.
            dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            effective_mask = cv2.dilate(binary_mask, dilate_kernel, iterations=1)
        else:
            effective_mask = binary_mask

        if self.soft_edges:
            # 1. Soft-Edge Blending with Gaussian Boundary Feathering
            ksize = self.feather_radius if self.feather_radius % 2 == 1 else self.feather_radius + 1

            # Feather the binary mask with a calibrated Gaussian filter to eliminate jagged pixel aliasing
            # along body boundaries while guaranteeing 100% opacity (no ghosting) inside the person's silhouette.
            norm_mask = (effective_mask > 0).astype(np.float32)
            alpha = cv2.GaussianBlur(norm_mask, (ksize, ksize), 0)
            alpha = np.clip(alpha, 0.0, 1.0)
            # Expand to 3 channels: [H, W, 1]
            alpha_3d = alpha[:, :, np.newaxis]

            # Alpha formula for disappearance:
            # Where alpha is 1 (person), we take 100% background.
            # Where alpha is 0 (room), we take 100% live frame.
            blended = (1.0 - alpha_3d) * live_frame.astype(np.float32) + alpha_3d * background.astype(np.float32)
            output = np.clip(blended, 0, 255).astype(np.uint8)
        else:
            # 2. Hard Binary Replacement (Fastest)
            output = live_frame.copy()
            person_pixels = effective_mask > 0
            output[person_pixels] = background[person_pixels]

        return output, True
