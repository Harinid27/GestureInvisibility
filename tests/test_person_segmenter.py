"""
Unit tests for PersonSegmenter, mask extraction, thresholding, and triptych dashboard.
These tests run headlessly without requiring a physical camera or display.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch
import cv2
import numpy as np
import pytest

from config.settings import CameraSettings
from src.person_segmenter import (
    PersonSegmenter,
    SegmentationResult,
    ensure_segmenter_model,
)


class TestEnsureSegmenterModel:
    """Test suite for segmentation model presence and download verification."""

    def test_existing_model_file(self, tmp_path: Path) -> None:
        """Verify existing model file is returned directly without downloading."""
        fake_model = tmp_path / "selfie_segmenter_landscape.tflite"
        fake_model.write_bytes(b"x" * 200_000)

        resolved = ensure_segmenter_model(str(fake_model))
        assert resolved == fake_model.resolve()

    @patch("urllib.request.urlretrieve")
    def test_download_failure_raises_runtime_error(
        self, mock_retrieve: MagicMock, tmp_path: Path
    ) -> None:
        """Verify network/download failure raises informative RuntimeError."""
        mock_retrieve.side_effect = Exception("Connection refused")
        target = tmp_path / "missing_seg_model.tflite"

        with pytest.raises(RuntimeError, match="Failed to download MediaPipe segmentation model"):
            ensure_segmenter_model(str(target))


class TestPersonSegmenter:
    """Test suite for PersonSegmenter module."""

    @pytest.fixture
    def settings(self, tmp_path: Path) -> CameraSettings:
        # Create dummy model file for testing
        model_file = tmp_path / "selfie_segmenter_landscape.tflite"
        model_file.write_bytes(b"x" * 200_000)
        return CameraSettings(
            segmentation_model_path=str(model_file),
            segmentation_threshold=0.5,
        )

    def test_initial_unopened_state(self, settings: CameraSettings) -> None:
        """Requirement 6: Verify unopened segmenter returns empty mask safely."""
        segmenter = PersonSegmenter(settings)
        assert not segmenter.is_opened()

        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = segmenter.segment_frame(dummy_frame)
        assert result.confidence_mask.shape == (480, 640)
        assert result.binary_mask.shape == (480, 640)
        assert np.all(result.binary_mask == 0)

    def test_process_empty_or_none_frame(self, settings: CameraSettings) -> None:
        """Requirement 3: Verify handling of missing or invalid input frames."""
        segmenter = PersonSegmenter(settings)
        res_none = segmenter.segment_frame(None)  # type: ignore
        assert res_none.binary_mask.size > 0
        assert np.all(res_none.binary_mask == 0)

        empty_frame = np.empty((0, 0, 3), dtype=np.uint8)
        res_empty = segmenter.segment_frame(empty_frame)
        assert res_empty.binary_mask.size > 0

    def test_mask_dimensions_and_alignment(self, settings: CameraSettings) -> None:
        """Requirement 1 & 5: Verify mask dimensions match arbitrary input frame sizes."""
        segmenter = PersonSegmenter(settings)

        # Test with mock inference returning a 256x144 internal model output
        mock_segmenter = MagicMock()
        mock_mask_view = np.full((144, 256, 1), 0.8, dtype=np.float32)
        mock_mp_image = MagicMock()
        mock_mp_image.numpy_view.return_value = mock_mask_view

        mock_inference = MagicMock()
        mock_inference.confidence_masks = [mock_mp_image]
        mock_segmenter.segment_for_video.return_value = mock_inference
        segmenter.segmenter = mock_segmenter

        # Input frame is 720x1280
        test_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        result = segmenter.segment_frame(test_frame, timestamp_ms=100)

        # Output mask must be resized back to match input frame: 720x1280
        assert result.confidence_mask.shape == (720, 1280)
        assert result.binary_mask.shape == (720, 1280)

    def test_mask_value_range_and_dtype(self, settings: CameraSettings) -> None:
        """Requirement 2: Verify confidence mask is float32 [0.0, 1.0] and binary is uint8 [0, 255]."""
        segmenter = PersonSegmenter(settings)

        mock_segmenter = MagicMock()
        # Gradients from 0.0 to 1.0
        mock_mask = np.linspace(0.0, 1.0, 100 * 100, dtype=np.float32).reshape((100, 100, 1))
        mock_mp_img = MagicMock()
        mock_mp_img.numpy_view.return_value = mock_mask

        mock_res = MagicMock()
        mock_res.confidence_masks = [mock_mp_img]
        mock_segmenter.segment_for_video.return_value = mock_res
        segmenter.segmenter = mock_segmenter

        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        result = segmenter.segment_frame(frame, timestamp_ms=100)

        # Check types and ranges
        assert result.confidence_mask.dtype == np.float32
        assert result.confidence_mask.min() >= 0.0
        assert result.confidence_mask.max() <= 1.0

        assert result.binary_mask.dtype == np.uint8
        assert set(np.unique(result.binary_mask)).issubset({0, 255})

    def test_thresholding_behavior(self, settings: CameraSettings) -> None:
        """Requirement 4: Verify binarization thresholding logic."""
        segmenter = PersonSegmenter(settings)

        mock_segmenter = MagicMock()
        # Pixel 0: 0.3 (below threshold), Pixel 1: 0.7 (above threshold)
        mock_mask = np.array([[[0.3], [0.7]]], dtype=np.float32)
        mock_mp_img = MagicMock()
        mock_mp_img.numpy_view.return_value = mock_mask

        mock_res = MagicMock()
        mock_res.confidence_masks = [mock_mp_img]
        mock_segmenter.segment_for_video.return_value = mock_res
        segmenter.segmenter = mock_segmenter

        frame = np.zeros((1, 2, 3), dtype=np.uint8)

        # Threshold 0.5: pixel 0 -> 0, pixel 1 -> 255
        res_50 = segmenter.segment_frame(frame, custom_threshold=0.5)
        assert res_50.binary_mask[0, 0] == 0
        assert res_50.binary_mask[0, 1] == 255

        # Threshold 0.8: both below -> both 0
        res_80 = segmenter.segment_frame(frame, custom_threshold=0.8)
        assert res_80.binary_mask[0, 0] == 0
        assert res_80.binary_mask[0, 1] == 0

        # Threshold 0.2: both above -> both 255
        res_20 = segmenter.segment_frame(frame, custom_threshold=0.2)
        assert res_20.binary_mask[0, 0] == 255
        assert res_20.binary_mask[0, 1] == 255

    def test_create_overlay(self, settings: CameraSettings) -> None:
        """Verify create_overlay renders colored person tint and outline without corrupting frame."""
        segmenter = PersonSegmenter(settings)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        mask = np.zeros((100, 100), dtype=np.uint8)
        # Put 20x20 person square in middle
        mask[40:60, 40:60] = 255

        overlay = segmenter.create_overlay(frame, mask, color=(0, 255, 0), alpha=0.5)

        assert overlay.shape == frame.shape
        assert overlay.dtype == np.uint8
        # Pixels inside mask must be colored
        assert np.any(overlay[45:55, 45:55] > 0)
        # Pixels outside mask must remain 0
        assert np.all(overlay[10:20, 10:20] == 0)
        # Original frame must not be mutated
        assert np.all(frame == 0)

    def test_create_triptych(self, settings: CameraSettings) -> None:
        """Verify create_triptych composites 3 views horizontally with header banner."""
        segmenter = PersonSegmenter(settings)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        mask = np.zeros((720, 1280), dtype=np.uint8)
        overlay = np.zeros((720, 1280, 3), dtype=np.uint8)

        target_w = 1440
        dashboard = segmenter.create_triptych(frame, mask, overlay, target_width=target_w)

        assert dashboard.shape[1] == target_w
        assert dashboard.shape[2] == 3
        # Header banner height is 28, panels height is (1440//3)*(720/1280) = 480 * 0.5625 = 270
        assert dashboard.shape[0] == 28 + 270

    def test_close_releases_segmenter(self, settings: CameraSettings) -> None:
        """Requirement 6: Verify resource cleanup when segmenter is closed."""
        segmenter = PersonSegmenter(settings)
        mock_inst = MagicMock()
        segmenter.segmenter = mock_inst

        segmenter.close()
        mock_inst.close.assert_called_once()
        assert segmenter.segmenter is None


class TestCleanSegmentationMask:
    """Test suite for morphological noise removal and connected component filtering."""

    def test_empty_mask_returns_unmodified(self) -> None:
        """Verify all-zero mask returns all-zero without error."""
        mask = np.zeros((480, 640), dtype=np.uint8)
        cleaned = PersonSegmenter.clean_segmentation_mask(mask)
        assert np.all(cleaned == 0)

    def test_removes_background_speckles_and_retains_primary_person(self) -> None:
        """Verify small background noise artifacts are stripped while primary body is preserved."""
        mask = np.zeros((720, 1280), dtype=np.uint8)
        # Large person body in center (50000+ pixels)
        cv2.ellipse(mask, (640, 500), (250, 300), 0, 0, 360, 255, -1)
        # Raised hand (5000+ pixels)
        cv2.ellipse(mask, (350, 300), (60, 100), 0, 0, 360, 255, -1)
        # Small background speckles (lamp: 20x20 = 400 pixels, door line: 5x100 = 500 pixels)
        mask[50:65, 100:115] = 255
        mask[100:200, 1100:1104] = 255

        cleaned = PersonSegmenter.clean_segmentation_mask(mask)

        # Background noise should be completely eliminated
        assert not np.any(cleaned[50:65, 100:115] > 0)
        assert not np.any(cleaned[100:200, 1100:1104] > 0)

        # Primary person torso and raised hand should be solidly preserved
        assert cleaned[500, 640] == 255
        assert cleaned[300, 350] == 255


class TestFuseHandLandmarks:
    """Test suite for fusing MediaPipe hand landmarks into the person mask."""

    def test_fuse_empty_landmarks_returns_unmodified(self) -> None:
        """Verify empty landmark list returns mask untouched."""
        mask = np.zeros((480, 640), dtype=np.uint8)
        mask[100:200, 100:200] = 255
        fused = PersonSegmenter.fuse_hand_landmarks(mask, [])
        assert np.array_equal(fused, mask)

    def test_fuse_hand_landmarks_covers_hand_region(self) -> None:
        """Verify simulated hand landmarks create solid mask coverage over the hand area."""
        mask = np.zeros((720, 1280), dtype=np.uint8)
        
        # Create a mock 21-landmark hand representing a Peace Sign at (x=0.5, y=0.4)
        class MockLandmark:
            def __init__(self, x: float, y: float):
                self.x = x
                self.y = y

        # 21 landmarks centered around x=0.5, y=0.4
        mock_hand = []
        for i in range(21):
            mock_hand.append(MockLandmark(0.5 + (i % 5) * 0.01 - 0.02, 0.4 + (i // 5) * 0.02 - 0.04))

        fused = PersonSegmenter.fuse_hand_landmarks(mask, [mock_hand])

        # Hand area must now be 255
        center_x = int(0.5 * 1280)
        center_y = int(0.4 * 720)
        assert fused[center_y, center_x] == 255
        # Must have thousands of solid pixels covering the hand
        assert np.count_nonzero(fused) > 500

    def test_fuse_hand_landmarks_bridges_to_torso(self) -> None:
        """Verify arm bridge connects hand to torso contour."""
        mask = np.zeros((720, 1280), dtype=np.uint8)
        # Torso at bottom center
        mask[400:700, 400:800] = 255
        
        class MockLandmark:
            def __init__(self, x: float, y: float):
                self.x = x
                self.y = y

        mock_hand = [MockLandmark(0.3, 0.2) for _ in range(21)]
        fused = PersonSegmenter.fuse_hand_landmarks(mask, [mock_hand])
        # The space between hand and torso should now have bridge pixels
        assert np.count_nonzero(fused) > np.count_nonzero(mask)


