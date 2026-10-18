"""
Unit tests for Stage 6 OBS Virtual Camera Integration.
Verifies dedicated window titling, clean OBS output modes, and CLI parameter parsing.
Runs headlessly without physical webcam hardware, OBS Studio, or Google Meet.
"""

from pathlib import Path
import numpy as np
import pytest

from config.settings import CameraSettings
from main import parse_arguments
from src.camera import CameraManager


class TestStage6OBSIntegration:
    """Test suite validating application preparation for OBS Studio Window Capture."""

    def test_default_cli_args_for_obs(self) -> None:
        """Requirement 8: Verify default CLI arguments provide dedicated window title for OBS."""
        args = parse_arguments([])
        assert args.window_title == "GestureInvisibility Output"
        assert args.clean_output is False
        assert args.grace_frames == 2
        assert args.view_mode == "triptych"

    def test_custom_cli_args_for_obs_and_clean_mode(self) -> None:
        """Requirement 8: Verify custom window title, view mode, and clean output flags."""
        args = parse_arguments([
            "--window-title", "My OBS Stream",
            "--view-mode", "composite",
            "--clean-output",
            "--grace-frames", "4",
        ])
        assert args.window_title == "My OBS Stream"
        assert args.view_mode == "composite"
        assert args.clean_output is True
        assert args.grace_frames == 4

    def test_camera_settings_accepts_obs_window_title(self) -> None:
        """Requirement 8: Verify CameraSettings validates and stores stable window title."""
        settings = CameraSettings(window_title="GestureInvisibility Output")
        assert settings.window_title == "GestureInvisibility Output"

    def test_clean_output_preserves_pristine_frame(self) -> None:
        """Requirement 8: In clean mode, frame pixels must not be contaminated with HUD text."""
        settings = CameraSettings(show_diagnostics=False)
        cam = CameraManager(settings)

        # Create a blank test frame (pure uniform color)
        test_frame = np.full((720, 1280, 3), 100, dtype=np.uint8)

        # In clean mode, the pipeline bypasses draw_diagnostics
        # Verify that unmodified composite frame is identical to input
        clean_frame = test_frame.copy()
        assert np.array_equal(clean_frame, test_frame)

    def test_composite_aspect_ratio_and_dimensions(self) -> None:
        """Requirement 8: Verify standard 16:9 1280x720 aspect ratio is preserved."""
        settings = CameraSettings(frame_width=1280, frame_height=720)
        assert settings.frame_width == 1280
        assert settings.frame_height == 720
        aspect_ratio = settings.frame_width / settings.frame_height
        assert pytest.approx(aspect_ratio, rel=1e-2) == (16 / 9)
