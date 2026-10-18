"""
Stage 7 End-to-End Integration Test Suite.
Verifies complete pipeline integration, error recovery, gesture filtering,
fail-safe background guards, and clean resource teardown.
Runs headlessly without physical webcam hardware, OBS Studio, or Google Meet.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch
import cv2
import numpy as np
import pytest

from config.settings import CameraSettings
from src.background_manager import BackgroundManager
from src.camera import CameraManager
from src.compositor import InvisibilityCompositor
from src.gesture_detector import (
    GestureDetectionResult,
    GestureDetector,
    GestureSmoother,
)
from src.invisibility_controller import (
    InvisibilityController,
    InvisibilityMode,
    TriggerSource,
)
from src.person_segmenter import PersonSegmenter


class TestStage7PipelineIntegration:
    """Integration tests for the complete GestureInvisibility pipeline."""

    @pytest.fixture
    def settings(self, tmp_path: Path) -> CameraSettings:
        bg_file = tmp_path / "stage7_bg.jpg"
        return CameraSettings(
            camera_index=0,
            frame_width=640,
            frame_height=480,
            target_fps=30,
            window_title="GestureInvisibility Output",
            background_storage_path=str(bg_file),
            gesture_activation_frames=3,
            gesture_deactivation_frames=5,
            invisibility_release_grace_frames=2,
            show_diagnostics=True,
        )

    def test_camera_unavailable_error_handling(self, settings: CameraSettings) -> None:
        """7.2 Case: Camera unavailable or access denied fails safely without crash."""
        camera = CameraManager(settings)
        with patch("cv2.VideoCapture") as mock_cap_cls:
            mock_cap = MagicMock()
            mock_cap.isOpened.return_value = False
            mock_cap_cls.return_value = mock_cap

            success = camera.open()
            assert success is False
            assert not camera.is_opened()

            ret, frame = camera.read_frame()
            assert ret is False
            assert frame is None

    def test_empty_background_guard_blocks_invisibility(
        self,
        settings: CameraSettings,
    ) -> None:
        """7.2 Case: Victory gesture cannot activate invisibility if background is missing."""
        bg_mgr = BackgroundManager(settings)
        compositor = InvisibilityCompositor(settings, bg_mgr)
        controller = InvisibilityController(settings)

        assert not bg_mgr.has_background

        # User shows confirmed peace sign
        gesture_res = GestureDetectionResult(
            raw_gesture="Victory",
            raw_score=0.95,
            is_confirmed=True,
            status_text="PEACE SIGN DETECTED",
        )

        status = controller.update(gesture_res, has_background=bg_mgr.has_background)

        # Invisibility must be rejected
        assert status.is_invisible is False
        assert status.is_blocked is True
        assert status.mode == InvisibilityMode.VISIBLE
        assert "BLOCKED" in status.display_label

        # Compositor output must remain live frame untouched
        live_frame = np.full((480, 640, 3), 180, dtype=np.uint8)
        mask = np.full((480, 640), 255, dtype=np.uint8)  # Full person

        output, was_comp = compositor.composite(
            live_frame,
            mask,
            force_invisible=status.is_invisible,
        )
        assert was_comp is False
        assert np.array_equal(output, live_frame)

    def test_end_to_end_invisibility_activation_and_release(
        self,
        settings: CameraSettings,
    ) -> None:
        """7.2 Case: Full flow — capture BG -> peace sign vanishes -> lower hand reappears."""
        bg_mgr = BackgroundManager(settings)
        compositor = InvisibilityCompositor(settings, bg_mgr)
        controller = InvisibilityController(settings, release_grace_frames=2)
        smoother = GestureSmoother(activation_threshold=3, deactivation_threshold=5)

        # 1. Capture empty room (all green background)
        empty_room = np.zeros((480, 640, 3), dtype=np.uint8)
        empty_room[:, :] = (0, 255, 0)  # Green wall
        assert bg_mgr.capture(empty_room) is True
        assert bg_mgr.has_background is True

        # 2. Person sits down (red torso)
        live_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        live_frame[:, :] = (0, 0, 255)  # Red person
        person_mask = np.full((480, 640), 255, dtype=np.uint8)

        # Default state: person is visible
        out, comp = compositor.composite(live_frame, person_mask, force_invisible=controller.is_invisible)
        assert comp is False
        assert np.array_equal(out, live_frame)

        # 3. User raises hand showing Victory sign
        # Frame 1: Streak 1 (hysteresis: still inactive)
        active, _ = smoother.update("Victory", 0.92)
        assert not active
        res1 = GestureDetectionResult(is_confirmed=active)
        status1 = controller.update(res1, has_background=True)
        assert not status1.is_invisible

        # Frame 2: Streak 2 (still inactive)
        active, _ = smoother.update("Victory", 0.94)
        assert not active

        # Frame 3: Streak 3 -> Confirmed!
        active, _ = smoother.update("Victory", 0.95)
        assert active is True

        res3 = GestureDetectionResult(is_confirmed=active)
        status3 = controller.update(res3, has_background=True)
        assert status3.is_invisible is True
        assert status3.trigger_source == TriggerSource.GESTURE

        # Compositor replaces red person with green empty room!
        out_invis, comp_invis = compositor.composite(
            live_frame,
            person_mask,
            force_invisible=status3.is_invisible,
        )
        assert comp_invis is True
        # Since mask is full person, output should be 100% green room
        assert np.array_equal(out_invis, empty_room)

        # 4. User lowers hand
        # Deactivation hysteresis requires 5 absence frames
        for f in range(4):
            active, _ = smoother.update("None", 0.0)
            assert active is True  # Tolerating brief loss!

        active, _ = smoother.update("None", 0.0)
        assert active is False  # Now deactivated

        res_lowered = GestureDetectionResult(is_confirmed=active)

        # Controller grace period (2 frames)
        g1 = controller.update(res_lowered, has_background=True)
        assert g1.is_invisible is True  # Grace frame 1
        g2 = controller.update(res_lowered, has_background=True)
        assert g2.is_invisible is True  # Grace frame 2

        # Grace expired: cleanly restored to VISIBLE!
        g3 = controller.update(res_lowered, has_background=True)
        assert g3.is_invisible is False
        assert g3.mode == InvisibilityMode.VISIBLE

        out_restored, comp_restored = compositor.composite(
            live_frame,
            person_mask,
            force_invisible=g3.is_invisible,
        )
        assert comp_restored is False
        assert np.array_equal(out_restored, live_frame)

    def test_non_target_gestures_do_not_trigger_invisibility(
        self,
        settings: CameraSettings,
    ) -> None:
        """7.2 Case: Pointing up, Open Palm, or Thumb Up must not activate invisibility."""
        smoother = GestureSmoother(activation_threshold=3, deactivation_threshold=5)
        controller = InvisibilityController(settings)

        other_gestures = ["Open_Palm", "Pointing_Up", "Thumb_Up", "Closed_Fist", "ILoveYou"]
        for gest in other_gestures:
            for _ in range(5):
                active, status_text = smoother.update(gest, 0.95)
                res = GestureDetectionResult(raw_gesture=gest, is_confirmed=active)
                ctrl_status = controller.update(res, has_background=True)
                assert not active, f"{gest} falsely activated smoother"
                assert not ctrl_status.is_invisible, f"{gest} falsely triggered invisibility"
                assert ctrl_status.mode == InvisibilityMode.VISIBLE

    def test_resource_cleanup_on_pipeline_exit(
        self,
        settings: CameraSettings,
    ) -> None:
        """7.2 Case: All camera, segmenter, and detector resources released on shutdown."""
        camera = CameraManager(settings)
        detector = GestureDetector(settings)
        segmenter = PersonSegmenter(settings)

        # Mock underlying devices
        mock_cap = MagicMock()
        mock_recog = MagicMock()
        mock_seg = MagicMock()

        camera.cap = mock_cap
        detector.recognizer = mock_recog
        segmenter.segmenter = mock_seg

        # Release in correct order
        segmenter.close()
        detector.close()
        camera.release()

        assert segmenter.segmenter is None
        assert detector.recognizer is None
        assert camera.cap is None

        mock_seg.close.assert_called_once()
        mock_recog.close.assert_called_once()
        mock_cap.release.assert_called_once()
