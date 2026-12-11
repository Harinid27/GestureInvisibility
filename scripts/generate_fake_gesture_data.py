# scripts/generate_fake_gesture_data.py
"""Generate a small synthetic hand‑landmark dataset for quick training.

The file `data/gesture_dataset/hand_landmarks.csv` will be created with two
gesture classes: `peace` and `open`.  Each sample is a 63‑dimensional vector of
random floats in the range [0, 1] (the same range used by MediaPipe normalized
landmarks).  This allows the MLP training script to run without requiring a
live webcam.
"""

import csv
import random
from pathlib import Path

OUTPUT_CSV = Path("data") / "gesture_dataset" / "hand_landmarks.csv"
OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

NUM_SAMPLES_PER_CLASS = 50

random.seed(42)

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    # Header
    header = ["label"] + [f"v{i}" for i in range(63)]
    writer.writerow(header)
    # Peace samples
    for _ in range(NUM_SAMPLES_PER_CLASS):
        row = ["peace"] + [random.random() for _ in range(63)]
        writer.writerow(row)
    # Open hand samples
    for _ in range(NUM_SAMPLES_PER_CLASS):
        row = ["open"] + [random.random() for _ in range(63)]
        writer.writerow(row)

print(f"Synthetic gesture dataset written to {OUTPUT_CSV}")
