"""
Unit tests for CameraManager, FPSCounter, and diagnostic overlay rendering.
These tests run in headless environments without requiring physical webcam hardware.
"""

from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from config.settings import CameraSettings
from src.camera import CameraManager, FPSCounter


class TestFPSCounter:
    """Test suite for the FPS counter."""

    def test_initial_state(self) -> None:
        """Verify initial FPS counter is zero."""
        counter = FPSCounter()
        assert counter.fps == 0.0

    def test_fps_calculation_with_mock_time(self) -> None:
        """Verify FPS calculation using deterministic timestamps."""
        counter = FPSCounter(window_size=5)

        with patch("time.perf_counter") as mock_time:
            # Frame 1 at t = 10.00
            mock_time.return_value = 10.00
            fps1 = counter.tick()
            assert fps1 == 0.0  # Only one timestamp, delta not established yet

            # Frame 2 at t = 10.03333 (~30 FPS, delta = 0.03333s)
            mock_time.return_value = 10.033333
            fps2 = counter.tick()
            assert pytest.approx(fps2, rel=1e-2) == 30.0

            # Frame 3 at t = 10.06666
            mock_time.return_value = 10.066666
            fps3 = counter.tick()
            assert pytest.approx(fps3, rel=1e-2) == 30.0

    def test_reset(self) -> None:
        """Verify reset clears history."""
        counter = FPSCounter()
        counter.reset()
        assert counter.fps == 0.0


class TestCameraManager:
    """Test suite for CameraManager."""

    @pytest.fixture
    def default_settings(self) -> CameraSettings:
        return CameraSettings(camera_index=0, frame_width=1280, frame_height=720)

    def test_initial_state(self, default_settings: CameraSettings) -> None:
        """Verify newly created CameraManager has no active stream."""
        cam = CameraManager(default_settings)
        assert not cam.is_opened()
        assert cam.actual_width == 0
        assert cam.actual_height == 0

    def test_read_frame_when_closed(self, default_settings: CameraSettings) -> None:
        """Verify read_frame returns (False, None) when camera is not open."""
        cam = CameraManager(default_settings)
        success, frame = cam.read_frame()
        assert not success
        assert frame is None

    def test_draw_diagnostics_produces_valid_output(
        self, default_settings: CameraSettings
    ) -> None:
        """Verify draw_diagnostics annotates frame without shape or dtype distortion."""
        cam = CameraManager(default_settings)
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        annotated = cam.draw_diagnostics(dummy_frame, custom_status="Test Status")

        # Dimensions and dtype must match
        assert annotated.shape == dummy_frame.shape
        assert annotated.dtype == dummy_frame.dtype
        # Diagnostics should have modified some pixels (not completely black)
        assert np.any(annotated > 0)
        # Original dummy_frame must remain unmodified (defensive copy)
        assert np.all(dummy_frame == 0)

    def test_draw_diagnostics_with_active_gesture(
        self, default_settings: CameraSettings
    ) -> None:
        """Verify draw_diagnostics renders active PEACE SIGN DETECTED status banner."""
        cam = CameraManager(default_settings)
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        annotated = cam.draw_diagnostics(
            dummy_frame,
            custom_status="Stage 2: Gesture Detection",
            gesture_status="PEACE SIGN DETECTED",
            raw_gesture="Victory",
            raw_confidence=0.95,
        )
        assert annotated.shape == dummy_frame.shape
        assert np.any(annotated > 0)

    @patch("cv2.VideoCapture")
    def test_open_failure_handling(
        self, mock_cv2_capture: MagicMock, default_settings: CameraSettings
    ) -> None:
        """Verify camera open returns False cleanly when capture device cannot be opened."""
        mock_instance = MagicMock()
        mock_instance.isOpened.return_value = False
        mock_cv2_capture.return_value = mock_instance

        cam = CameraManager(default_settings)
        result = cam.open()

        assert result is False
        assert not cam.is_opened()

    @patch("cv2.VideoCapture")
    def test_context_manager_raises_on_failure(
        self, mock_cv2_capture: MagicMock, default_settings: CameraSettings
    ) -> None:
        """Verify context manager raises RuntimeError on hardware open failure."""
        mock_instance = MagicMock()
        mock_instance.isOpened.return_value = False
        mock_cv2_capture.return_value = mock_instance

        cam = CameraManager(default_settings)
        with pytest.raises(RuntimeError, match="Failed to open webcam"):
            with cam:
                pass

    @patch("cv2.destroyAllWindows")
    def test_safe_release(
        self, mock_destroy: MagicMock, default_settings: CameraSettings
    ) -> None:
        """Verify release calls hardware release and window destruction."""
        cam = CameraManager(default_settings)
        mock_cap = MagicMock()
        cam.cap = mock_cap

        cam.release()

        mock_cap.release.assert_called_once()
        mock_destroy.assert_called_once()
        assert cam.cap is None
