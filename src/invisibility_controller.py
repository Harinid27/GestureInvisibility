"""
GestureInvisibility - Gesture-Driven Invisibility Controller Module
==================================================================
Manages the application's visual visibility state machine (VISIBLE vs INVISIBLE).

AIML & Software Engineering Concept:
------------------------------------
In computer vision applications, separating "perception" (gesture recognition,
person segmentation) from "state control" (invisibility state machine) is an
essential design pattern (Single Responsibility Principle).

Why a dedicated controller?
1. Perception is probabilistic: AI models output confidence scores and landmarks
   that can occasionally drop for a single frame due to fast movement or lighting changes.
2. Visual state must be stable: Users expect smooth, predictable behavior. If the camera
   feed rapidly switched between visible and invisible on single-frame dropouts, the video
   would flicker violently.
3. Decoupling: The gesture detector only answers "Is a peace sign visible?". The controller
   answers "Should the user be invisible right now, taking into account background availability,
   manual user overrides, and temporal smoothing?".

State Machine:
--------------
- VISIBLE: Live webcam feed is passed through untouched.
- INVISIBLE: Person segmentation mask replaces person pixels with captured background.
- BLOCKED: Gesture is detected, but no background has been captured yet. Remains VISIBLE
  with a prominent warning banner.
"""

from dataclasses import dataclass
from enum import Enum
import logging
import time
from typing import Optional, Tuple

from config.settings import CameraSettings
from src.gesture_detector import GestureDetectionResult

logger = logging.getLogger("InvisibilityController")


class InvisibilityMode(str, Enum):
    """Operational visual output modes."""
    VISIBLE = "VISIBLE"
    INVISIBLE = "INVISIBLE"


class TriggerSource(str, Enum):
    """Source causing the current invisibility state."""
    NONE = "NONE"
    GESTURE = "GESTURE"
    MANUAL = "MANUAL"


@dataclass
class ControllerStatus:
    """Snapshot of current invisibility controller state for UI and preview rendering."""
    is_invisible: bool
    mode: InvisibilityMode
    trigger_source: TriggerSource
    display_label: str
    is_blocked: bool
    warning_message: str
    consecutive_gesture_frames: int
    grace_frames_remaining: int


class InvisibilityController:
    """State machine governing real-time invisibility based on gestures and manual controls."""

    def __init__(
        self,
        settings: Optional[CameraSettings] = None,
        release_grace_frames: int = 2,
    ) -> None:
        """Initialize InvisibilityController.

        Args:
            settings: Optional CameraSettings instance for default configurations.
            release_grace_frames: Extra grace frames to retain invisibility if hand drops
                                 momentarily before returning to VISIBLE mode (default: 2).
        """
        self.settings = settings
        self.release_grace_frames = max(0, release_grace_frames)

        # Internal state
        self._mode: InvisibilityMode = InvisibilityMode.VISIBLE
        self._trigger_source: TriggerSource = TriggerSource.NONE
        self._manual_override: bool = False
        self._grace_counter: int = 0
        self._consecutive_gesture_frames: int = 0
        self._last_state_change_time: float = time.time()
        self._warning_message: str = ""
        self._is_blocked: bool = False

    @property
    def is_invisible(self) -> bool:
        """True if the compositor should replace the person with the background."""
        return self._mode == InvisibilityMode.INVISIBLE

    @property
    def mode(self) -> InvisibilityMode:
        """Current InvisibilityMode (VISIBLE or INVISIBLE)."""
        return self._mode

    @property
    def trigger_source(self) -> TriggerSource:
        """Current TriggerSource (GESTURE, MANUAL, or NONE)."""
        return self._trigger_source

    @property
    def manual_override(self) -> bool:
        """True if manual invisibility toggle is locked ON."""
        return self._manual_override

    @property
    def is_blocked(self) -> bool:
        """True if invisibility was requested but blocked due to missing background."""
        return self._is_blocked

    @property
    def warning_message(self) -> str:
        """Current user guidance or warning message."""
        return self._warning_message

    def toggle_manual(self, has_background: bool) -> bool:
        """Toggle manual invisibility override (keyboard 'I' shortcut).

        Args:
            has_background: True if empty background is captured and loaded.

        Returns:
            The resulting boolean invisibility state.
        """
        if not self._manual_override:
            # Attempting to activate manual invisibility
            if not has_background:
                self._warning_message = "CANNOT DISAPPEAR: Capture background first (Press [B])"
                self._is_blocked = True
                logger.warning("Manual invisibility rejected: No background captured.")
                return False

            self._manual_override = True
            self._mode = InvisibilityMode.INVISIBLE
            self._trigger_source = TriggerSource.MANUAL
            self._is_blocked = False
            self._warning_message = "MANUAL INVISIBILITY ACTIVE (Press 'I' to return to normal)"
            logger.info("Manual invisibility activated via keyboard override.")
            return True
        else:
            # Deactivating manual invisibility
            self._manual_override = False
            self._mode = InvisibilityMode.VISIBLE
            self._trigger_source = TriggerSource.NONE
            self._is_blocked = False
            self._warning_message = ""
            logger.info("Manual invisibility deactivated. Returning to gesture control.")
            return False

    def update(
        self,
        gesture_result: GestureDetectionResult,
        has_background: bool,
    ) -> ControllerStatus:
        """Update the state machine on every video frame.

        Logic flow:
        1. If manual override is locked ON, maintain INVISIBLE mode unless background is lost.
        2. If gesture is confirmed (Victory sign):
           - If background is captured -> Transition to / maintain INVISIBLE (GESTURE).
           - If background is missing -> Stay VISIBLE, set blocked flag and guidance warning.
        3. If gesture is NOT detected:
           - If currently INVISIBLE via gesture:
             Count down grace frames (to prevent dropouts from sudden motion).
             When grace frames expire, cleanly return to VISIBLE mode.
           - If already VISIBLE: maintain VISIBLE.

        Args:
            gesture_result: Output from GestureDetector containing is_confirmed status.
            has_background: True if a valid background frame is loaded in memory.

        Returns:
            ControllerStatus snapshot.
        """
        gesture_active = gesture_result.is_confirmed

        # Case 1: Manual Override is locked ON
        if self._manual_override:
            if not has_background:
                self._manual_override = False
                self._mode = InvisibilityMode.VISIBLE
                self._trigger_source = TriggerSource.NONE
                self._is_blocked = True
                self._warning_message = "Background removed! Invisibility deactivated."
            else:
                self._mode = InvisibilityMode.INVISIBLE
                self._trigger_source = TriggerSource.MANUAL
                self._is_blocked = False
                self._warning_message = "MANUAL INVISIBILITY ACTIVE (Press 'I' to disable)"
            return self.get_status()

        # Case 2: Gesture is Active (Peace Sign confirmed by hysteresis smoother)
        if gesture_active:
            self._consecutive_gesture_frames += 1
            self._grace_counter = self.release_grace_frames

            if not has_background:
                # User is showing peace sign, but hasn't stepped aside to capture empty room
                self._mode = InvisibilityMode.VISIBLE
                self._trigger_source = TriggerSource.NONE
                self._is_blocked = True
                self._warning_message = "PEACE SIGN DETECTED! Step aside & press [B] to capture background first!"
            else:
                if self._mode != InvisibilityMode.INVISIBLE:
                    logger.info("Invisibility activated by PEACE SIGN.")
                    self._last_state_change_time = time.time()

                self._mode = InvisibilityMode.INVISIBLE
                self._trigger_source = TriggerSource.GESTURE
                self._is_blocked = False
                self._warning_message = ""

        # Case 3: Gesture is Inactive (Hand lowered or no gesture)
        else:
            self._consecutive_gesture_frames = 0

            if self._mode == InvisibilityMode.INVISIBLE and self._trigger_source == TriggerSource.GESTURE:
                # Apply release grace frames before snapping back to visible
                if self._grace_counter > 0:
                    self._grace_counter -= 1
                    # Keep invisible during grace period
                else:
                    self._mode = InvisibilityMode.VISIBLE
                    self._trigger_source = TriggerSource.NONE
                    self._is_blocked = False
                    self._warning_message = ""
                    logger.info("Invisibility deactivated: Reappearing (Gesture released).")
                    self._last_state_change_time = time.time()
            else:
                # Already visible
                self._mode = InvisibilityMode.VISIBLE
                self._trigger_source = TriggerSource.NONE
                self._is_blocked = False
                if not has_background:
                    self._warning_message = ""

        return self.get_status()

    def get_status(self) -> ControllerStatus:
        """Produce an immutable snapshot of current controller metrics."""
        if self._is_blocked:
            display_label = "BLOCKED (CAPTURE BG FIRST)"
        elif self._mode == InvisibilityMode.INVISIBLE:
            if self._trigger_source == TriggerSource.GESTURE:
                display_label = "INVISIBLE (PEACE SIGN)"
            else:
                display_label = "INVISIBLE (MANUAL 'I')"
        else:
            display_label = "VISIBLE"

        return ControllerStatus(
            is_invisible=(self._mode == InvisibilityMode.INVISIBLE),
            mode=self._mode,
            trigger_source=self._trigger_source,
            display_label=display_label,
            is_blocked=self._is_blocked,
            warning_message=self._warning_message,
            consecutive_gesture_frames=self._consecutive_gesture_frames,
            grace_frames_remaining=self._grace_counter,
        )

    def reset(self) -> None:
        """Reset state machine to initial VISIBLE state."""
        self._mode = InvisibilityMode.VISIBLE
        self._trigger_source = TriggerSource.NONE
        self._manual_override = False
        self._grace_counter = 0
        self._consecutive_gesture_frames = 0
        self._is_blocked = False
        self._warning_message = ""
