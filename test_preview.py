"""
GestureInvisibility - Quick Visual Camera Test
==============================================
Runs a 10-second interactive preview window to verify that OpenCV can display
frames on your Windows desktop.
"""

import time
import cv2
import numpy as np

print("==================================================")
print("GestureInvisibility - Quick Visual Test")
print("==================================================")
print("1. Opening camera index 0 via DirectShow...")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("DirectShow failed, trying default backend...")
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("[ERROR] Could not open camera. Is it in use by Zoom/Teams/Browser?")
    exit(1)

window_name = "GestureInvisibility - Visual Test Window"
cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
cv2.moveWindow(window_name, 100, 100)

print(f"2. Camera opened! Window created: '{window_name}'.")
print("3. Streaming for 10 seconds. Press 'Q' or 'ESC' to exit early.")

start_time = time.time()
frame_count = 0

while time.time() - start_time < 10:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("[WARNING] Frame drop...")
        continue

    frame_count += 1
    # Add high-visibility banner
    cv2.putText(
        frame,
        f"LIVE CAMERA TEST - Frame {frame_count}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Press 'Q' or 'ESC' to close",
        (30, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 220, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.imshow(window_name, frame)

    if frame_count == 1:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord('q'), ord('Q'), 27):
        print("Exit key pressed.")
        break

cap.release()
cv2.destroyAllWindows()
print(f"Test complete! Processed {frame_count} frames.")
