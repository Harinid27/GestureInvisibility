"""
Unit tests for GestureSmoother, GestureDetector, and hysteresis state transitions.
These tests run headlessly without requiring a physical camera or display.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from config.settings import CameraSettings
from src.gesture_detector import (
    GestureDetectionResult,
    GestureDetector,
    GestureSmoother,
    check_geometric_victory,
    ensure_model_asset,
)


class TestGestureSmoother:
    """Test suite for the dual-threshold hysteresis temporal smoother."""

    @pytest.fixture
    def smoother(self) -> GestureSmoother:
        """Create a smoother requiring 3 frames to activate and 5 frames to deactivate."""
        return GestureSmoother(
            activation_threshold=3,
            deactivation_threshold=5,
            target_gesture="Victory",
            min_confidence=0.5,
        )

    def test_initial_state(self, smoother: GestureSmoother) -> None:
        """Verify initial state is inactive with zero streaks."""
        assert not smoother.is_active
        assert smoother.positive_streak == 0
        assert smoother.negative_streak == 0

    def test_no_hand_detected_maintains_inactive(self, smoother: GestureSmoother) -> None:
        """Requirement 1: Frames with no hand maintain NO GESTURE."""
        for _ in range(10):
            is_active, status = smoother.update("None", 0.0)
            assert not is_active
            assert status == "NO GESTURE"

    def test_victory_gesture_activates_after_threshold(self, smoother: GestureSmoother) -> None:
        """Requirement 2: Consecutive Victory detections activate PEACE SIGN DETECTED."""
        # Frame 1: Streak 1, still inactive
        active1, status1 = smoother.update("Victory", 0.90)
        assert not active1
        assert status1 == "NO GESTURE"
        assert smoother.positive_streak == 1

        # Frame 2: Streak 2, still inactive
        active2, status2 = smoother.update("Victory", 0.85)
        assert not active2
        assert status2 == "NO GESTURE"
        assert smoother.positive_streak == 2

        # Frame 3: Streak 3 -> Hits activation threshold (3) -> Turns ACTIVE!
        active3, status3 = smoother.update("Victory", 0.95)
        assert active3
        assert status3 == "PEACE SIGN DETECTED"
        assert smoother.is_active

    def test_other_gestures_do_not_activate(self, smoother: GestureSmoother) -> None:
        """Requirement 3: Non-Victory gestures (Closed_Fist, Pointing_Up, etc.) do NOT activate."""
        distractor_gestures = [
            ("Closed_Fist", 0.95),
            ("Open_Palm", 0.90),
            ("Pointing_Up", 0.88),
            ("Thumb_Up", 0.92),
            ("ILoveYou", 0.89),
        ]
        for gesture, score in distractor_gestures:
            for _ in range(5):
                active, status = smoother.update(gesture, score)
                assert not active
                assert status == "NO GESTURE"

    def test_temporary_loss_does_not_flicker(self, smoother: GestureSmoother) -> None:
        """Requirement 4: Temporary dropouts (< deactivation_threshold) do NOT cause flickering."""
        # Step 1: Activate the gesture
        for _ in range(3):
            smoother.update("Victory", 0.90)
        assert smoother.is_active

        # Step 2: Temporary loss for 1 frame (e.g. motion blur)
        active, status = smoother.update("None", 0.0)
        assert active  # Remains active!
        assert status == "PEACE SIGN DETECTED"
        assert smoother.negative_streak == 1

        # Step 3: Temporary loss for 2nd and 3rd frame
        smoother.update("None", 0.0)
        smoother.update("None", 0.0)
        assert smoother.is_active  # Still active because threshold is 5!

        # Step 4: Hand recovers on 4th frame
        active_rec, status_rec = smoother.update("Victory", 0.92)
        assert active_rec
        assert status_rec == "PEACE SIGN DETECTED"
        assert smoother.negative_streak == 0  # Streak reset

    def test_sustained_absence_resets_state(self, smoother: GestureSmoother) -> None:
        """Requirement 5: Sustained absence (>= 5 frames) resets the active gesture state."""
        # Step 1: Activate
        for _ in range(3):
            smoother.update("Victory", 0.90)
        assert smoother.is_active

        # Step 2: Feed 4 absent frames (still active)
        for _ in range(4):
            smoother.update("None", 0.0)
            assert smoother.is_active

        # Step 3: 5th absent frame hits deactivation threshold -> flips to inactive!
        active5, status5 = smoother.update("None", 0.0)
        assert not active5
        assert status5 == "NO GESTURE"
        assert not smoother.is_active

    def test_low_confidence_victory_ignored(self, smoother: GestureSmoother) -> None:
        """Verify that Victory detections below min_confidence threshold do not trigger activation."""
        for _ in range(10):
            active, status = smoother.update("Victory", 0.35)  # Below 0.5
            assert not active
            assert status == "NO GESTURE"

    def test_reset(self, smoother: GestureSmoother) -> None:
        """Verify reset clears active state and streaks."""
        for _ in range(3):
            smoother.update("Victory", 0.90)
        assert smoother.is_active

        smoother.reset()
        assert not smoother.is_active
        assert smoother.positive_streak == 0
        assert smoother.negative_streak == 0


class TestEnsureModelAsset:
    """Test suite for model asset presence and download verification."""

    def test_existing_model_file(self, tmp_path: Path) -> None:
        """Verify existing model file is returned directly without network call."""
        fake_model = tmp_path / "gesture_recognizer.task"
        fake_model.write_bytes(b"x" * 2_000_000)

        resolved = ensure_model_asset(str(fake_model))
        assert resolved == fake_model.resolve()

    @patch("urllib.request.urlretrieve")
    def test_download_failure_raises_runtime_error(
        self, mock_retrieve: MagicMock, tmp_path: Path
    ) -> None:
        """Verify network/download failure raises informative RuntimeError."""
        mock_retrieve.side_effect = Exception("Connection timed out")
        target = tmp_path / "missing_model.task"

        with pytest.raises(RuntimeError, match="Failed to download MediaPipe gesture recognizer model"):
            ensure_model_asset(str(target))


class TestGestureDetector:
    """Test suite for GestureDetector module."""

    @pytest.fixture
    def settings(self, tmp_path: Path) -> CameraSettings:
        # Create dummy model file for testing initialization
        model_file = tmp_path / "gesture_recognizer.task"
        model_file.write_bytes(b"x" * 2_000_000)
        return CameraSettings(
            gesture_model_path=str(model_file),
            gesture_activation_frames=2,
            gesture_deactivation_frames=3,
        )

    def test_initial_unopened_state(self, settings: CameraSettings) -> None:
        """Requirement 6: Verify unopened detector returns empty detection safely."""
        detector = GestureDetector(settings)
        assert not detector.is_opened()

        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = detector.process_frame(dummy_frame)
        assert result.raw_gesture == "None"
        assert not result.is_confirmed
        assert result.status_text == "NO GESTURE"

    def test_process_empty_frame(self, settings: CameraSettings) -> None:
        """Verify empty or None frame input returns empty detection without crash."""
        detector = GestureDetector(settings)
        res_none = detector.process_frame(None)  # type: ignore
        assert res_none.status_text == "NO GESTURE"

        empty_frame = np.empty((0, 0, 3), dtype=np.uint8)
        res_empty = detector.process_frame(empty_frame)
        assert res_empty.status_text == "NO GESTURE"

    def test_draw_landmarks_without_landmarks_returns_unmodified(
        self, settings: CameraSettings
    ) -> None:
        """Verify draw_landmarks returns original frame if no hands were detected."""
        detector = GestureDetector(settings)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = GestureDetectionResult()

        output = detector.draw_landmarks(frame, result)
        assert np.array_equal(output, frame)

    def test_draw_landmarks_renders_skeleton(self, settings: CameraSettings) -> None:
        """Verify draw_landmarks draws keypoint circles and skeleton lines on detected hands."""
        detector = GestureDetector(settings)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Mock 21 landmarks
        mock_hand = []
        for i in range(21):
            mock_lm = MagicMock()
            mock_lm.x = 0.5 + (i * 0.01)
            mock_lm.y = 0.5 + (i * 0.01)
            mock_hand.append(mock_lm)

        result = GestureDetectionResult(
            raw_gesture="Victory",
            is_confirmed=True,
            status_text="PEACE SIGN DETECTED",
            hand_landmarks=[mock_hand],
        )

        annotated = detector.draw_landmarks(frame, result)
        assert annotated.shape == frame.shape
        assert np.any(annotated > 0)  # Landmarks rendered
        assert np.all(frame == 0)     # Original untouched

    def test_close_releases_recognizer(self, settings: CameraSettings) -> None:
        """Requirement 6: Verify resource cleanup when detector is closed."""
        detector = GestureDetector(settings)
        mock_rec = MagicMock()
        detector.recognizer = mock_rec

        detector.close()
        mock_rec.close.assert_called_once()
        assert detector.recognizer is None


class TestGeometricVictoryValidator:
    """Test suite for rotational-invariant geometric victory gesture validator."""

    class DummyLandmark:
        def __init__(self, x: float, y: float, z: float = 0.0) -> None:
            self.x = x
            self.y = y
            self.z = z

    def test_insufficient_landmarks_returns_false(self) -> None:
        """Verify fewer than 21 landmarks safely returns False."""
        short_list = [self.DummyLandmark(0.5, 0.5) for _ in range(10)]
        assert check_geometric_victory(short_list) is False

    def test_victory_gesture_returns_true(self) -> None:
        """Verify hand with index and middle extended and ring and pinky curled returns True."""
        landmarks = [self.DummyLandmark(0.5, 0.8) for _ in range(21)]
        landmarks[0] = self.DummyLandmark(0.5, 0.8)   # Wrist
        # Index: extended
        landmarks[5] = self.DummyLandmark(0.45, 0.52)  # MCP
        landmarks[6] = self.DummyLandmark(0.43, 0.40)  # PIP
        landmarks[8] = self.DummyLandmark(0.41, 0.20)  # TIP
        # Middle: extended
        landmarks[9] = self.DummyLandmark(0.50, 0.50)  # MCP
        landmarks[10] = self.DummyLandmark(0.50, 0.38) # PIP
        landmarks[12] = self.DummyLandmark(0.50, 0.18) # TIP
        # Ring: curled
        landmarks[13] = self.DummyLandmark(0.55, 0.52) # MCP
        landmarks[14] = self.DummyLandmark(0.55, 0.60) # PIP
        landmarks[16] = self.DummyLandmark(0.55, 0.68) # TIP
        # Pinky: curled
        landmarks[17] = self.DummyLandmark(0.60, 0.55) # MCP
        landmarks[18] = self.DummyLandmark(0.60, 0.63) # PIP
        landmarks[20] = self.DummyLandmark(0.60, 0.70) # TIP

        assert check_geometric_victory(landmarks) is True

    def test_open_palm_returns_false(self) -> None:
        """Verify open palm with all fingers extended returns False."""
        landmarks = [self.DummyLandmark(0.5, 0.8) for _ in range(21)]
        for i, (mcp, pip, tip) in enumerate([(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]):
            landmarks[mcp] = self.DummyLandmark(0.4 + i * 0.07, 0.50)
            landmarks[pip] = self.DummyLandmark(0.4 + i * 0.07, 0.35)
            landmarks[tip] = self.DummyLandmark(0.4 + i * 0.07, 0.18)

        assert check_geometric_victory(landmarks) is False

    def test_pointing_up_returns_false(self) -> None:
        """Verify single finger pointing up returns False."""
        landmarks = [self.DummyLandmark(0.5, 0.8) for _ in range(21)]
        # Index extended
        landmarks[5] = self.DummyLandmark(0.45, 0.50)
        landmarks[6] = self.DummyLandmark(0.45, 0.35)
        landmarks[8] = self.DummyLandmark(0.45, 0.18)
        # Others curled
        for mcp, pip, tip in [(9, 10, 12), (13, 14, 16), (17, 18, 20)]:
            landmarks[mcp] = self.DummyLandmark(0.50, 0.50)
            landmarks[pip] = self.DummyLandmark(0.50, 0.60)
            landmarks[tip] = self.DummyLandmark(0.50, 0.70)

        assert check_geometric_victory(landmarks) is False

    def test_fist_returns_false(self) -> None:
        """Verify closed fist returns False."""
        landmarks = [self.DummyLandmark(0.5, 0.8) for _ in range(21)]
        for mcp, pip, tip in [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]:
            landmarks[mcp] = self.DummyLandmark(0.50, 0.50)
            landmarks[pip] = self.DummyLandmark(0.50, 0.60)
            landmarks[tip] = self.DummyLandmark(0.50, 0.70)

        assert check_geometric_victory(landmarks) is False

