# scripts/evaluation.py
"""
Phase 2 – Segmentation Boundary Evaluation

This script provides a repeatable workflow to evaluate the person segmentation
module (`src.person_segmenter.PersonSegmenter`).  It expects a directory of
input images and a matching directory of ground‑truth binary masks.  For each
image the script:

1. Runs the segmentation model to obtain a mask.
2. Computes IoU, Dice, precision, and recall against the ground‑truth mask.
3. Measures the processing latency.
4. Saves a side‑by‑side visual comparison (input, ground‑truth mask, predicted
   mask, and optional composited background) to the output folder.

Usage:
```bash
python scripts/evaluation.py \
    --input_dir data/eval/images \
    --gt_dir   data/eval/masks   \
    --bg_path  data/captured_background.jpg \
    --output_dir eval_results
```

The script prints a summary table with average metrics and the mean latency.
"""

import argparse
import os
from pathlib import Path
from typing import Tuple, List

import cv2
import numpy as np

# Lazy import to avoid heavy dependencies during import time
try:
    from src.person_segmenter import PersonSegmenter
except Exception:
    PersonSegmenter = None


def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float, float, float]:
    """Return IoU, Dice, precision, recall for binary masks.

    Both `pred` and `gt` are expected to be uint8 arrays with values 0 or 255.
    """
    pred_bin = (pred > 0).astype(np.uint8)
    gt_bin = (gt > 0).astype(np.uint8)
    intersection = np.logical_and(pred_bin, gt_bin).sum()
    union = np.logical_or(pred_bin, gt_bin).sum()
    tp = intersection
    fp = pred_bin.sum() - tp
    fn = gt_bin.sum() - tp
    iou = intersection / union if union != 0 else 1.0
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) != 0 else 1.0
    precision = tp / (tp + fp) if (tp + fp) != 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) != 0 else 1.0
    return iou, dice, precision, recall


def create_composite(live: np.ndarray, mask: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Simple hard‑binary compositing used for visual comparison.

    `mask` is a binary (0/255) segmentation mask.
    """
    bg_resized = cv2.resize(background, (live.shape[1], live.shape[0]), interpolation=cv2.INTER_LINEAR)
    comp = live.copy()
    person_pixels = mask > 0
    comp[person_pixels] = bg_resized[person_pixels]
    return comp


def main(args: argparse.Namespace) -> None:
    if PersonSegmenter is None:
        raise RuntimeError("PersonSegmenter could not be imported. Ensure the virtual environment is activated.")
    segmenter = PersonSegmenter()
    # Ensure the segmenter is opened (uses its internal model)
    if not segmenter.open():
        raise RuntimeError("Failed to open PersonSegmenter model.")

    input_paths = sorted(Path(args.input_dir).glob("*.jpg"))
    gt_paths = sorted(Path(args.gt_dir).glob("*.png"))
    if len(input_paths) != len(gt_paths):
        raise ValueError("Number of input images and ground‑truth masks must match.")

    background = cv2.imread(args.bg_path) if args.bg_path else None
    os.makedirs(args.output_dir, exist_ok=True)

    metrics: List[Tuple[float, float, float, float]] = []
    latencies: List[float] = []

    for img_path, gt_path in zip(input_paths, gt_paths):
        img = cv2.imread(str(img_path))
        gt_mask = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        start = time.time()
        seg_res = segmenter.segment_frame(img)
        pred_mask = seg_res.binary_mask
        latency = (time.time() - start) * 1000
        latencies.append(latency)
        iou, dice, prec, rec = compute_metrics(pred_mask, gt_mask)
        metrics.append((iou, dice, prec, rec))
        # Visual comparison
        if background is not None:
            comp = create_composite(img, pred_mask, background)
        else:
            comp = img
        gt_color = cv2.cvtColor(gt_mask, cv2.COLOR_GRAY2BGR)
        pred_color = cv2.cvtColor(pred_mask, cv2.COLOR_GRAY2BGR)
        comparison = cv2.hconcat([img, gt_color, pred_color, comp])
        out_name = Path(args.output_dir) / f"{img_path.stem}_compare.jpg"
        cv2.imwrite(str(out_name), comparison)

    avg_iou = np.mean([m[0] for m in metrics])
    avg_dice = np.mean([m[1] for m in metrics])
    avg_prec = np.mean([m[2] for m in metrics])
    avg_rec = np.mean([m[3] for m in metrics])
    avg_lat = np.mean(latencies)
    print("--- Evaluation Summary ---")
    print(f"Samples evaluated: {len(metrics)}")
    print(f"Mean IoU:   {avg_iou:.4f}")
    print(f"Mean Dice:  {avg_dice:.4f}")
    print(f"Mean Precision: {avg_prec:.4f}")
    print(f"Mean Recall:    {avg_rec:.4f}")
    print(f"Mean latency per frame: {avg_lat:.2f} ms")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Segmentation evaluation workflow (Phase 2)")
    parser.add_argument("--input_dir", required=True, help="Directory with input RGB images (e.g., *.jpg)")
    parser.add_argument("--gt_dir", required=True, help="Directory with ground‑truth binary masks (same base names)")
    parser.add_argument("--bg_path", default=None, help="Optional background image for composite visualisation")
    parser.add_argument("--output_dir", default="eval_results", help="Directory where side‑by‑side images will be saved")
    args = parser.parse_args()
    main(args)
