# scripts/generate_dummy_data.py
"""Create a minimal synthetic dataset for Phase 2 evaluation.
Generates:
- data/eval/images/01.jpg (solid red image)
- data/eval/masks/01.png (binary mask covering top‑left quadrant)
- data/captured_background.jpg (solid green background)
"""
import os
from pathlib import Path
import cv2
import numpy as np

# Directories
base = Path(".")
img_dir = base / "data" / "eval" / "images"
mask_dir = base / "data" / "eval" / "masks"
bg_path = base / "data" / "captured_background.jpg"

for d in [img_dir, mask_dir]:
    d.mkdir(parents=True, exist_ok=True)

# Create a red image (100x100)
red_img = np.zeros((100, 100, 3), dtype=np.uint8)
red_img[:] = (0, 0, 255)  # BGR red
cv2.imwrite(str(img_dir / "01.jpg"), red_img)

# Create a mask: top‑left 50x50 = person (255), rest background (0)
mask = np.zeros((100, 100), dtype=np.uint8)
mask[:50, :50] = 255
cv2.imwrite(str(mask_dir / "01.png"), mask)

# Create a green background image (same size)
bg = np.zeros((100, 100, 3), dtype=np.uint8)
bg[:] = (0, 255, 0)  # BGR green
cv2.imwrite(str(bg_path), bg)

print("Dummy data generated at", img_dir, mask_dir, bg_path)
