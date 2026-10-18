"""
Unit tests for InvisibilityController (Stage 5 Requirement).
Tests run headlessly without physical webcam, GPU, or display.
"""

from pathlib import Path
import pytest

from config.settings import CameraSettings
from src.gesture_detector import GestureDetectionResult
from src.invisibility_controller import (
    ControllerStatus,
    InvisibilityController,
    InvisibilityMode,
    TriggerSource,
)


@pytest.fixture
def controller() -> InvisibilityController:
    """Create a fresh InvisibilityController with 2 grace frames."""
    return InvisibilityController(release_grace_frames=2)


@pytest.fixture
def gesture_peace_confirmed() -> GestureDetectionResult:
    """Mock gesture result where Victory is confirmed."""
    return GestureDetectionResult(
        raw_gesture="Victory",
        raw_score=0.95,
        is_confirmed=True,
        status_text="PEACE SIGN DETECTED",
        handedness="Right",
    )


@pytest.fixture
def gesture_none() -> GestureDetectionResult:
    """Mock gesture result where no gesture is active."""
    return GestureDetectionResult(
        raw_gesture="None",
        raw_score=0.0,
        is_confirmed=False,
        status_text="NO GESTURE",
        handedness="None",
    )


class TestInvisibilityController:
    """Test suite for gesture-driven state management."""

    def test_initial_state(self, controller: InvisibilityController) -> None:
        """Verify initial state is VISIBLE and not blocked."""
        assert not controller.is_invisible
        assert controller.mode == InvisibilityMode.VISIBLE
        assert controller.trigger_source == TriggerSource.NONE
        assert not controller.is_blocked
        assert not controller.manual_override

        status = controller.get_status()
        assert status.mode == InvisibilityMode.VISIBLE
        assert status.display_label == "VISIBLE"

    def test_peace_sign_activates_invisibility_with_background(
        self,
        controller: InvisibilityController,
        gesture_peace_confirmed: GestureDetectionResult,
    ) -> None:
        """Requirement 1 & 2: Peace sign activates INVISIBLE mode when background is present."""
        status = controller.update(gesture_peace_confirmed, has_background=True)

        assert controller.is_invisible
        assert status.is_invisible
        assert status.mode == InvisibilityMode.INVISIBLE
        assert status.trigger_source == TriggerSource.GESTURE
        assert "PEACE SIGN" in status.display_label
        assert not status.is_blocked

    def test_holding_peace_sign_maintains_invisibility_without_toggle(
        self,
        controller: InvisibilityController,
        gesture_peace_confirmed: GestureDetectionResult,
    ) -> None:
        """Requirement 3: Holding the peace sign maintains invisibility, never toggling back and forth."""
        for frame in range(1, 20):
            status = controller.update(gesture_peace_confirmed, has_background=True)
            assert controller.is_invisible, f"Failed at frame {frame}"
            assert status.mode == InvisibilityMode.INVISIBLE
            assert status.trigger_source == TriggerSource.GESTURE
            assert status.consecutive_gesture_frames == frame

    def test_lowering_hand_reappears_after_grace_frames(
        self,
        controller: InvisibilityController,
        gesture_peace_confirmed: GestureDetectionResult,
        gesture_none: GestureDetectionResult,
    ) -> None:
        """Requirement 4: Lowering hand returns to VISIBLE mode after release grace frames."""
        # 1. Activate
        controller.update(gesture_peace_confirmed, has_background=True)
        assert controller.is_invisible

        # 2. Lower hand (Frame 1: Grace frame 1, remains invisible)
        status1 = controller.update(gesture_none, has_background=True)
        assert controller.is_invisible
        assert status1.grace_frames_remaining == 1

        # 3. Frame 2: Grace frame 2, remains invisible
        status2 = controller.update(gesture_none, has_background=True)
        assert controller.is_invisible
        assert status2.grace_frames_remaining == 0

        # 4. Frame 3: Grace period expired -> cleanly reappears (VISIBLE)
        status3 = controller.update(gesture_none, has_background=True)
        assert not controller.is_invisible
        assert status3.mode == InvisibilityMode.VISIBLE
        assert status3.trigger_source == TriggerSource.NONE
        assert status3.display_label == "VISIBLE"

    def test_missing_background_blocks_invisibility_safely(
        self,
        controller: InvisibilityController,
        gesture_peace_confirmed: GestureDetectionResult,
    ) -> None:
        """Requirement 7: Without background, application does not disappear, warns user."""
        status = controller.update(gesture_peace_confirmed, has_background=False)

        assert not controller.is_invisible
        assert status.mode == InvisibilityMode.VISIBLE
        assert status.is_blocked
        assert "BLOCKED" in status.display_label
        assert "capture background first" in status.warning_message.lower()

    def test_manual_toggle_fallback(
        self,
        controller: InvisibilityController,
        gesture_none: GestureDetectionResult,
    ) -> None:
        """Requirement 8: Manual 'I' toggle activates and deactivates invisibility independently."""
        # 1. Toggle ON
        success_on = controller.toggle_manual(has_background=True)
        assert success_on is True
        assert controller.is_invisible
        assert controller.manual_override

        status = controller.update(gesture_none, has_background=True)
        assert status.is_invisible
        assert status.trigger_source == TriggerSource.MANUAL
        assert "MANUAL" in status.display_label

        # 2. Toggle OFF
        success_off = controller.toggle_manual(has_background=True)
        assert success_off is False
        assert not controller.is_invisible
        assert not controller.manual_override

        status_off = controller.update(gesture_none, has_background=True)
        assert not status_off.is_invisible
        assert status_off.mode == InvisibilityMode.VISIBLE

    def test_manual_toggle_rejected_when_background_missing(
        self,
        controller: InvisibilityController,
    ) -> None:
        """Manual toggle must be rejected if no background is present."""
        success = controller.toggle_manual(has_background=False)
        assert success is False
        assert not controller.is_invisible
        assert controller.is_blocked
        assert "CANNOT DISAPPEAR" in controller.warning_message

    def test_repeat_activation_sequence_deterministic(
        self,
        controller: InvisibilityController,
        gesture_peace_confirmed: GestureDetectionResult,
        gesture_none: GestureDetectionResult,
    ) -> None:
        """Requirement 5: Repeat show/lower cycle multiple times without glitches or memory leaks."""
        for cycle in range(5):
            # Show peace sign
            for _ in range(5):
                controller.update(gesture_peace_confirmed, has_background=True)
            assert controller.is_invisible, f"Cycle {cycle}: should be invisible"

            # Lower hand
            for _ in range(5):
                controller.update(gesture_none, has_background=True)
            assert not controller.is_invisible, f"Cycle {cycle}: should be visible"

    def test_reset_clears_all_state(
        self,
        controller: InvisibilityController,
        gesture_peace_confirmed: GestureDetectionResult,
    ) -> None:
        """Verify reset clears all active flags."""
        controller.toggle_manual(has_background=True)
        controller.update(gesture_peace_confirmed, has_background=True)
        assert controller.is_invisible

        controller.reset()
        assert not controller.is_invisible
        assert not controller.manual_override
        assert not controller.is_blocked
        assert controller.mode == InvisibilityMode.VISIBLE
