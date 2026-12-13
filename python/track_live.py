import os
import sys
import time

# let Python find the compiled vision_core module in ../build
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))

import cv2
import vision_core
from ultralytics import YOLO

MODEL = "yolo26n.pt"      # try "yolo26s.pt" to compare; later "models/best.pt"
SOURCE = 0                # camera index, or a video path like "data/test.mp4"
CONF = 0.05               # low on purpose, so we can see weak detections

model = YOLO(MODEL)
cap = vision_core.Capture(SOURCE, 640)
cap.start()

frames = 0
while True:
    f = cap.get(1000)                 # frame dict, or None on timeout
    if f is None:
        if cap.finished():
            print("capture ended before any frame arrived" if frames == 0
                  else f"capture ended after {frames} frames")
            break
        continue
    frames += 1

    frame = f["image"]                # 640x640 BGR, letterboxed by C++

    t0 = time.time()
    result = model.track(frame, persist=True, tracker="bytetrack.yaml",
                         conf=CONF, verbose=False)[0]
    ms = (time.time() - t0) * 1000
    print(f"{ms:.0f} ms",
          [(model.names[int(b.cls)], round(float(b.conf), 2)) for b in result.boxes])

    cv2.imshow("track", result.plot())    # boxes + track IDs drawn
    if cv2.waitKey(1) == 27:          # Esc
        break

cap.stop()
cv2.destroyAllWindows()