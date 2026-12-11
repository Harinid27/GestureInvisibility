# scripts/collect_gesture_data.py
"""Collect hand‑landmark data for custom gesture classification.

Usage (run inside the project's virtual environment):
```bash
python scripts/collect_gesture_data.py
```

The script opens the default webcam, runs MediaPipe Hands detection, and
writes a CSV file containing flattened normalized landmark vectors (x, y, z)
for each detected hand together with a user‑provided label.

Key bindings (press while a hand is visible):
- **p** – Peace / Victory sign (two fingers up)
- **o** – Open palm (all fingers spread)
- **f** – Fist (all fingers curled)
- **t** – Thumbs‑up
- **q** – Quit and finalize the CSV file

The output CSV is stored at `data/gesture_dataset/hand_landmarks.csv`.
Each row format:
```
label, x0, y0, z0, x1, y1, z1, ... , x20, y20, z20
```
All coordinates are normalized to [0, 1] by MediaPipe.
"""

import csv
import os
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUTPUT_CSV = Path("data") / "gesture_dataset" / "hand_landmarks.csv"
OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

# Mapping of keyboard keys to semantic gesture names
KEY_LABEL_MAP = {
    ord('p'): "peace",
    ord('o'): "open",
    ord('f'): "fist",
    ord('t'): "thumbs_up",
}

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------
def flatten_landmarks(landmarks):
    """Convert Mediapipe normalized landmarks to a flat list of floats.
    The result length is 21 * 3 = 63.
    """
    flat = []
    for lm in landmarks:
        flat.extend([lm.x, lm.y, lm.z])
    return flat

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam for data collection.")

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    # Open CSV for appending; write header if file is empty
    write_header = not OUTPUT_CSV.exists() or OUTPUT_CSV.stat().st_size == 0
    csv_file = open(OUTPUT_CSV, "a", newline="")
    writer = csv.writer(csv_file)
    if write_header:
        header = ["label"] + [f"v{i}" for i in range(63)]
        writer.writerow(header)

    print("[INFO] Press 'p' for peace, 'o' for open palm, 'f' for fist, 't' for thumbs‑up, 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        # Convert to RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        # Draw hand landmarks for visual feedback
        if result.multi_hand_landmarks:
            for hand_lm in result.multi_hand_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, hand_lm, mp.solutions.hands.HAND_CONNECTIONS
                )
        cv2.putText(frame, "Press key for gesture label (p/o/f/t) or q to quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Gesture Data Collection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key in KEY_LABEL_MAP and result.multi_hand_landmarks:
            label = KEY_LABEL_MAP[key]
            # Use the first detected hand (max_num_hands=1)
            flat = flatten_landmarks(result.multi_hand_landmarks[0].landmark)
            writer.writerow([label] + flat)
            csv_file.flush()
            print(f"[DATA] Recorded {label} sample (total rows: {csv_file.tell()})")
    # Cleanup
    csv_file.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"[DONE] Data saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
