"""
Unit tests for BackgroundManager and InvisibilityCompositor.
Tests run headlessly without requiring a physical camera, display, or GPU.
"""

from pathlib import Path
import cv2
import numpy as np
import pytest

from config.settings import CameraSettings
from src.background_manager import BackgroundManager
from src.compositor import InvisibilityCompositor


class TestBackgroundManager:
    """Test suite for BackgroundManager (Stage 4 requirement 3)."""

    @pytest.fixture
    def test_settings(self, tmp_path: Path) -> CameraSettings:
        bg_path = tmp_path / "test_bg.jpg"
        return CameraSettings(
            background_storage_path=str(bg_path),
            invisibility_soft_edges=True,
            invisibility_feather_radius=5,
        )

    def test_initial_state_empty(self, test_settings: CameraSettings) -> None:
        """Verify manager initializes with missing status when no file exists on disk."""
        bg_mgr = BackgroundManager(test_settings)
        assert not bg_mgr.has_background
        assert "MISSING" in bg_mgr.status_label
        assert bg_mgr.get_background() is None

    def test_capture_valid_frame(self, test_settings: CameraSettings) -> None:
        """Verify capturing a valid frame sets status to CAPTURED and persists to disk."""
        bg_mgr = BackgroundManager(test_settings)
        dummy_frame = np.full((480, 640, 3), 120, dtype=np.uint8)

        success = bg_mgr.capture(dummy_frame)
        assert success is True
        assert bg_mgr.has_background
        assert "CAPTURED" in bg_mgr.status_label
        assert "640x480" in bg_mgr.status_label

        # Check in-memory copy
        bg = bg_mgr.get_background()
        assert bg is not None
        assert bg.shape == (480, 640, 3)
        assert np.array_equal(bg, dummy_frame)

        # Check defensive copy: modifying original dummy_frame shouldn't change stored bg
        dummy_frame[0, 0] = [255, 255, 255]
        assert not np.array_equal(bg_mgr.get_background(), dummy_frame)

        # Check file was saved to disk
        assert Path(test_settings.background_storage_path).exists()

    def test_capture_invalid_frames(self, test_settings: CameraSettings) -> None:
        """Verify invalid, empty, or non-image inputs are rejected."""
        bg_mgr = BackgroundManager(test_settings)

        # None input
        assert bg_mgr.capture(None) is False
        assert not bg_mgr.has_background

        # Zero-sized image
        empty_frame = np.zeros((0, 0, 3), dtype=np.uint8)
        assert bg_mgr.capture(empty_frame) is False

        # Wrong dimensions (1D or 2D)
        invalid_1d = np.zeros((100,), dtype=np.uint8)
        assert bg_mgr.capture(invalid_1d) is False

    def test_load_existing_background_on_init(self, tmp_path: Path) -> None:
        """Verify manager automatically loads an existing background file on startup."""
        bg_path = tmp_path / "saved_bg.jpg"
        saved_img = np.full((240, 320, 3), 85, dtype=np.uint8)
        cv2.imwrite(str(bg_path), saved_img)

        settings = CameraSettings(background_storage_path=str(bg_path))
        bg_mgr = BackgroundManager(settings)

        assert bg_mgr.has_background
        assert "CAPTURED" in bg_mgr.status_label
        bg = bg_mgr.get_background()
        assert bg is not None
        assert bg.shape == (240, 320, 3)

    def test_get_background_with_resizing(self, test_settings: CameraSettings) -> None:
        """Verify requesting background with different target shape returns properly scaled image."""
        bg_mgr = BackgroundManager(test_settings)
        initial_frame = np.full((240, 320, 3), 100, dtype=np.uint8)
        bg_mgr.capture(initial_frame)

        # Request larger dimensions (480, 640, 3)
        resized_bg = bg_mgr.get_background(target_shape=(480, 640, 3))
        assert resized_bg is not None
        assert resized_bg.shape == (480, 640, 3)

    def test_clear_background(self, test_settings: CameraSettings) -> None:
        """Verify clearing background deletes in-memory data and removes the file."""
        bg_mgr = BackgroundManager(test_settings)
        frame = np.full((100, 100, 3), 50, dtype=np.uint8)
        bg_mgr.capture(frame)
        assert Path(test_settings.background_storage_path).exists()

        bg_mgr.clear(delete_file=True)
        assert not bg_mgr.has_background
        assert "MISSING" in bg_mgr.status_label
        assert not Path(test_settings.background_storage_path).exists()


class TestInvisibilityCompositor:
    """Test suite for InvisibilityCompositor (Stage 4 requirement 4)."""

    @pytest.fixture
    def setup_compositor(self, tmp_path: Path):
        bg_path = tmp_path / "test_bg.jpg"
        settings = CameraSettings(
            background_storage_path=str(bg_path),
            invisibility_soft_edges=True,
            invisibility_feather_radius=5,
        )
        bg_mgr = BackgroundManager(settings)
        compositor = InvisibilityCompositor(settings, bg_mgr)
        return settings, bg_mgr, compositor

    def test_initial_compositor_state(self, setup_compositor) -> None:
        """Compositor should start in VISIBLE mode (is_invisible=False)."""
        _, _, compositor = setup_compositor
        assert not compositor.is_invisible

    def test_cannot_activate_invisibility_without_background(self, setup_compositor) -> None:
        """Attempting to activate invisibility without background must fail safely."""
        _, bg_mgr, compositor = setup_compositor
        assert not bg_mgr.has_background

        # toggle() should return False (still not invisible)
        new_state = compositor.toggle()
        assert new_state is False
        assert not compositor.is_invisible

        # set_invisible(True) should return False
        success = compositor.set_invisible(True)
        assert success is False
        assert not compositor.is_invisible

    def test_activate_invisibility_with_background(self, setup_compositor) -> None:
        """With background captured, toggling invisibility succeeds."""
        _, bg_mgr, compositor = setup_compositor
        frame = np.full((480, 640, 3), 100, dtype=np.uint8)
        bg_mgr.capture(frame)

        new_state = compositor.toggle()
        assert new_state is True
        assert compositor.is_invisible

        # Toggle back to visible
        new_state_off = compositor.toggle()
        assert new_state_off is False
        assert not compositor.is_invisible

    def test_composite_visible_mode_returns_live_frame(self, setup_compositor) -> None:
        """In VISIBLE mode, output must be identical to the live camera frame."""
        _, bg_mgr, compositor = setup_compositor
        bg_frame = np.full((100, 100, 3), 10, dtype=np.uint8)
        live_frame = np.full((100, 100, 3), 200, dtype=np.uint8)
        mask = np.full((100, 100), 255, dtype=np.uint8)

        bg_mgr.capture(bg_frame)
        compositor.set_invisible(False)

        output, was_composited = compositor.composite(live_frame, mask)
        assert was_composited is False
        assert np.array_equal(output, live_frame)

    def test_composite_all_background_mask(self, setup_compositor) -> None:
        """When mask is all 0 (no person detected), composite should show live frame."""
        _, bg_mgr, compositor = setup_compositor
        bg_frame = np.full((100, 100, 3), 50, dtype=np.uint8)
        live_frame = np.full((100, 100, 3), 200, dtype=np.uint8)
        mask = np.zeros((100, 100), dtype=np.uint8)  # No person

        bg_mgr.capture(bg_frame)
        compositor.set_invisible(True)

        output, was_composited = compositor.composite(live_frame, mask)
        assert was_composited is True
        assert np.array_equal(output, live_frame)

    def test_composite_all_person_mask(self, setup_compositor) -> None:
        """When mask is all 255 (entire frame is person), composite should show background."""
        _, bg_mgr, compositor = setup_compositor
        compositor.soft_edges = False  # Hard replacement for exact pixel match

        bg_frame = np.full((100, 100, 3), 42, dtype=np.uint8)
        live_frame = np.full((100, 100, 3), 210, dtype=np.uint8)
        mask = np.full((100, 100), 255, dtype=np.uint8)  # Entire frame is person

        bg_mgr.capture(bg_frame)
        compositor.set_invisible(True)

        output, was_composited = compositor.composite(live_frame, mask)
        assert was_composited is True
        assert np.array_equal(output, bg_frame)

    def test_composite_partial_person_replacement(self, setup_compositor) -> None:
        """In hard mode, person region is replaced with background, non-person remains live."""
        _, bg_mgr, compositor = setup_compositor
        compositor.soft_edges = False

        bg_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        bg_frame[:] = (0, 255, 0)  # Green background

        live_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        live_frame[:] = (0, 0, 255)  # Red live feed

        # Person in top-left quadrant (50x50)
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[:50, :50] = 255

        bg_mgr.capture(bg_frame)
        compositor.set_invisible(True)

        output, was_composited = compositor.composite(live_frame, mask)
        assert was_composited is True

        # Top-left should be green (background replacing person)
        assert np.array_equal(output[:50, :50], bg_frame[:50, :50])
        # Bottom-right should be red (live frame preserved)
        assert np.array_equal(output[50:, 50:], live_frame[50:, 50:])

    def test_soft_edge_blending_gradient(self, setup_compositor) -> None:
        """Verify soft-edge blending creates smooth alpha transition across mask boundary."""
        settings, bg_mgr, compositor = setup_compositor
        compositor.soft_edges = True
        compositor.feather_radius = 5

        bg_frame = np.zeros((100, 100, 3), dtype=np.uint8)  # 0
        live_frame = np.full((100, 100, 3), 200, dtype=np.uint8)  # 200

        # Person on left half
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[:, :50] = 255

        bg_mgr.capture(bg_frame)
        compositor.set_invisible(True)

        output, was_composited = compositor.composite(live_frame, mask)
        assert was_composited is True

        # Far left deep in person area should be close to background (near 0)
        assert output[50, 10, 0] < 15
        # Far right deep in ambient area should be live frame (200)
        assert output[50, 90, 0] > 185
        # Boundary pixel near column 50 should have an intermediate blended value (between 0 and 200)
        assert 10 < output[50, 50, 0] < 190

    def test_composite_graceful_handling_invalid_inputs(self, setup_compositor) -> None:
        """Verify compositor handles None/invalid frames without crashing."""
        _, _, compositor = setup_compositor
        compositor.set_invisible(True)

        # None frame
        out, comp = compositor.composite(None, None)
        assert out is None
        assert comp is False
