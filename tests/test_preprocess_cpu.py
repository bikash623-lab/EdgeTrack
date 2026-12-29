import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))

import cv2
import numpy as np
import vision_core

VIDEO = "data/test.mp4"
CROP = [450, 0, 1450, 1080]

cap = vision_core.Capture(VIDEO, 640, CROP, True)
cap.start()
f = cap.get(3000)
cap.stop()
assert f is not None, "no frame came back"

ref = cv2.cvtColor(f["image"], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
ref = ref.transpose(2, 0, 1)[None]
t = f["tensor"]

print("C++ tensor :", t.shape, t.dtype)
print("Python ref :", ref.shape, ref.dtype)
print("max abs difference:", float(np.abs(t - ref).max()))
print("identical:", np.array_equal(t, ref))
assert t.shape == ref.shape and np.abs(t - ref).max() <= 1e-6
print("PASS")