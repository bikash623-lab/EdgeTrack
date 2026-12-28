import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))

import cv2
import numpy as np
import vision_core

VIDEO = "data/test.mp4"
CROP = (450, 0, 1450, 1080)


def letterbox(frame, size=640):          # copied from run_tracker_demo.py
    h, w = frame.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = round(w * scale), round(h * scale)
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = cv2.resize(frame, (new_w, new_h))
    return canvas, scale, pad_x, pad_y


ok, frame0 = cv2.VideoCapture(VIDEO).read()
assert ok, "could not read " + VIDEO
x1, y1, x2, y2 = CROP
ref, scale, pad_x, pad_y = letterbox(frame0[y1:y2, x1:x2])

cap = vision_core.Capture(VIDEO, 640, list(CROP))
cap.start()
f = cap.get(3000, True)
cap.stop()
assert f is not None, "no frame came back"

diff = np.abs(f["image"].astype(int) - ref.astype(int)).max()
print("letterboxed image: max pixel difference vs Python =", diff)
print("original frame identical:", np.array_equal(f["original"], frame0))
print("view size :", f["view_w"], f["view_h"], "(expected", x2 - x1, y2 - y1, ")")
print("crop xy   :", f["crop_x"], f["crop_y"], "(expected", x1, y1, ")")
print("scale     :", round(f["scale"], 4), "vs", round(scale, 4))
print("pad       :", f["pad_x"], f["pad_y"], "vs", pad_x, pad_y)
assert diff <= 1 and f["pad_x"] == pad_x and f["pad_y"] == pad_y
print("PASS")