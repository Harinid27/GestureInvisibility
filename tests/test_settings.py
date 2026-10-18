"""
Unit tests for GestureInvisibility settings and configuration.
"""

import os
import pytest

from config.settings import CameraSettings, get_default_settings


class TestCameraSettings:
    """Test suite for CameraSettings configuration dataclass."""

    def test_default_values(self) -> None:
        """Verify default settings align with Stage 1 specifications."""
        settings = CameraSettings()
        assert settings.camera_index == 0
        assert settings.frame_width == 1280
        assert settings.frame_height == 720
        assert settings.target_fps == 30
        assert settings.window_title == "GestureInvisibility - Webcam Test"
        assert settings.show_diagnostics is True
        assert ord("q") in settings.exit_keys
        assert ord("Q") in settings.exit_keys
        assert 27 in settings.exit_keys  # ESC key
        # Stage 2 defaults
        assert settings.gesture_model_path == "models/gesture_recognizer.task"
        assert settings.gesture_activation_frames == 3
        assert settings.gesture_deactivation_frames == 5
        assert settings.target_gesture == "Victory"
        assert settings.min_hand_detection_confidence == 0.5
        # Stage 3 defaults
        assert settings.segmentation_model_path == "models/selfie_segmenter_landscape.tflite"
        assert settings.segmentation_threshold == 0.5
        assert settings.view_mode == "triptych"

    def test_custom_valid_values(self) -> None:
        """Verify custom configurations can be instantiated."""
        settings = CameraSettings(
            camera_index=1,
            frame_width=640,
            frame_height=480,
            target_fps=60,
            window_title="Custom Title",
            show_diagnostics=False,
            gesture_activation_frames=2,
            gesture_deactivation_frames=4,
            min_hand_detection_confidence=0.7,
            segmentation_threshold=0.6,
            view_mode="overlay",
        )
        assert settings.camera_index == 1
        assert settings.frame_width == 640
        assert settings.frame_height == 480
        assert settings.target_fps == 60
        assert settings.window_title == "Custom Title"
        assert settings.show_diagnostics is False
        assert settings.gesture_activation_frames == 2
        assert settings.gesture_deactivation_frames == 4
        assert settings.min_hand_detection_confidence == 0.7
        assert settings.segmentation_threshold == 0.6
        assert settings.view_mode == "overlay"

    def test_immutability(self) -> None:
        """Verify CameraSettings is frozen (immutable) to prevent accidental runtime modification."""
        settings = CameraSettings()
        with pytest.raises(Exception):
            settings.camera_index = 2  # type: ignore

    def test_invalid_camera_index(self) -> None:
        """Verify negative camera index raises ValueError."""
        with pytest.raises(ValueError, match="camera_index must be non-negative"):
            CameraSettings(camera_index=-1)

    def test_invalid_dimensions(self) -> None:
        """Verify zero or negative dimensions raise ValueError."""
        with pytest.raises(ValueError, match="frame_width must be positive"):
            CameraSettings(frame_width=0)
        with pytest.raises(ValueError, match="frame_height must be positive"):
            CameraSettings(frame_height=-10)

    def test_invalid_target_fps(self) -> None:
        """Verify zero or negative target FPS raises ValueError."""
        with pytest.raises(ValueError, match="target_fps must be positive"):
            CameraSettings(target_fps=0)

    def test_invalid_window_title(self) -> None:
        """Verify empty window title raises ValueError."""
        with pytest.raises(ValueError, match="window_title cannot be empty"):
            CameraSettings(window_title="   ")

    def test_invalid_gesture_thresholds(self) -> None:
        """Verify non-positive gesture threshold frames raise ValueError."""
        with pytest.raises(ValueError, match="gesture_activation_frames must be >= 1"):
            CameraSettings(gesture_activation_frames=0)
        with pytest.raises(ValueError, match="gesture_deactivation_frames must be >= 1"):
            CameraSettings(gesture_deactivation_frames=-2)

    def test_invalid_confidence_scores(self) -> None:
        """Verify out-of-range confidence scores raise ValueError."""
        with pytest.raises(ValueError, match="min_hand_detection_confidence must be between 0.0 and 1.0"):
            CameraSettings(min_hand_detection_confidence=1.5)
        with pytest.raises(ValueError, match="min_hand_presence_confidence must be between 0.0 and 1.0"):
            CameraSettings(min_hand_presence_confidence=-0.1)

    def test_invalid_segmentation_settings(self) -> None:
        """Verify invalid segmentation parameters raise ValueError."""
        with pytest.raises(ValueError, match="segmentation_threshold must be between 0.0 and 1.0"):
            CameraSettings(segmentation_threshold=1.2)
        with pytest.raises(ValueError, match="view_mode must be one of"):
            CameraSettings(view_mode="invalid_mode")
        with pytest.raises(ValueError, match="segmentation_model_path cannot be empty"):
            CameraSettings(segmentation_model_path="   ")
        with pytest.raises(ValueError, match="invisibility_release_grace_frames must be non-negative"):
            CameraSettings(invisibility_release_grace_frames=-1)


class TestGetDefaultSettings:
    """Test suite for get_default_settings with environment variables."""

    def test_environment_variable_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Verify settings adhere to environment variable overrides when supplied."""
        monkeypatch.setenv("GESTURE_CAMERA_INDEX", "2")
        monkeypatch.setenv("GESTURE_FRAME_WIDTH", "1920")
        monkeypatch.setenv("GESTURE_FRAME_HEIGHT", "1080")
        monkeypatch.setenv("GESTURE_TARGET_FPS", "60")

        settings = get_default_settings()
        assert settings.camera_index == 2
        assert settings.frame_width == 1920
        assert settings.frame_height == 1080
        assert settings.target_fps == 60
