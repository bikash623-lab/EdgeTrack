"""Per-stage timing of the whole pipeline.

    python optimization/benchmark.py data/test.mp4 [frames]                          # Mac, ONNX
    SHOW=0 BACKEND=trt python3 optimization/benchmark.py data/test.mp4               # Nano, TensorRT
    CAPTURE=cpp BACKEND=trt python3 optimization/benchmark.py data/test.mp4          # C++ capture thread
    CAPTURE=cpp_tensor BACKEND=trt python3 optimization/benchmark.py data/test.mp4   # + C++ conversion

CAPTURE=py         : OpenCV reads and letterboxes in Python (decode and preprocess are timed separately)
CAPTURE=cpp        : vision_core does decode, crop and letterbox on its own thread;
                     "decode" below is the time get() waited, "preprocess" is BGR->RGB, /255, CHW in Python
CAPTURE=cpp_tensor : vision_core also does BGR->RGB, /255, CHW on its thread;
                     "preprocess" is then almost nothing

Prints the mean time of each stage, so you can see what to optimize.
Python 3.6 compatible.
"""
import os
import sys
import time
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from postprocess import postprocess
from tracker import Tracker
from backend import load_model

POST = os.environ.get("POST", "py")                      # "py" or "cpp"
if POST == "cpp":
    sys.path.insert(0, os.path.join(ROOT, "build"))
    import vision_core
    postprocess = vision_core.postprocess                # same arguments as the Python one

BACKEND = os.environ.get("BACKEND", "onnx")
CAPTURE = os.environ.get("CAPTURE", "py")                # "py", "cpp" or "cpp_tensor"
MODEL = os.path.join(ROOT, "models",
                     "yolo26n.onnx" if BACKEND == "onnx" else "yolov8n_fp16.engine")
SOURCE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "test.mp4")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 100      # frames to measure
WARMUP = 10                                              # frames to skip (first runs are slow)
CROP = (450, 0, 1450, 1080)                              # keep the same as run_tracker_demo.py
ALLOWED = {0, 1, 2, 3, 5, 7}


def letterbox(frame, size=640):
    h, w = frame.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = round(w * scale), round(h * scale)
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = cv2.resize(frame, (new_w, new_h))
    return canvas, scale, pad_x, pad_y


print("BACKEND:", BACKEND, "CAPTURE:", CAPTURE, "POST:", POST,
      "TRACKER:", os.environ.get("TRACKER", "py"), "MODEL:", MODEL)
model = load_model(BACKEND, MODEL)
TRACKER = os.environ.get("TRACKER", "py")
if TRACKER == "cpp":
    sys.path.insert(0, os.path.join(ROOT, "build"))
    import vision_core
    tracker = vision_core.Tracker()
else:
    tracker = Tracker()

if CAPTURE.startswith("cpp"):
    sys.path.insert(0, os.path.join(ROOT, "build"))
    import vision_core
    cap = vision_core.Capture(SOURCE, 640, list(CROP) if CROP else [], CAPTURE == "cpp_tensor")
    cap.start()
else:
    cap = cv2.VideoCapture(SOURCE)

names = ["decode", "preprocess", "model", "postprocess", "tracker"]
times = dict((n, []) for n in names)

for i in range(WARMUP + N):
    t0 = time.perf_counter()

    if CAPTURE.startswith("cpp"):
        f = cap.get(2000)
        if f is None:
            break
        canvas, scale, pad_x, pad_y = f["image"], f["scale"], f["pad_x"], f["pad_y"]
        vw, vh, cx1, cy1 = f["view_w"], f["view_h"], f["crop_x"], f["crop_y"]
        t1 = time.perf_counter()
    else:
        ok, frame = cap.read()
        if not ok:
            break
        t1 = time.perf_counter()
        if CROP:
            cx1, cy1, cx2, cy2 = CROP
            view = frame[cy1:cy2, cx1:cx2]
        else:
            cx1, cy1 = 0, 0
            view = frame
        vh, vw = view.shape[:2]
        canvas, scale, pad_x, pad_y = letterbox(view)

    if CAPTURE == "cpp_tensor":
        x = f["tensor"]
    else:
        x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = x.transpose(2, 0, 1)[None]
    t2 = time.perf_counter()

    out = model.infer(x)
    t3 = time.perf_counter()

    boxes, scores, class_ids = postprocess(out, scale, pad_x, pad_y, vw, vh,
                                           conf_threshold=0.3, iou_threshold=0.5)
    keep = [j for j, c in enumerate(class_ids) if int(c) in ALLOWED]
    boxes, scores, class_ids = boxes[keep], scores[keep], class_ids[keep]
    if len(boxes):
        boxes[:, [0, 2]] += cx1
        boxes[:, [1, 3]] += cy1
    t4 = time.perf_counter()

    tracker.update(boxes, scores, class_ids)
    t5 = time.perf_counter()

    if i >= WARMUP:
        for n, (a, b) in zip(names, [(t0, t1), (t1, t2), (t2, t3), (t3, t4), (t4, t5)]):
            times[n].append(1000.0 * (b - a))

if CAPTURE.startswith("cpp"):
    cap.stop()
else:
    cap.release()

count = len(times["model"])
if count == 0:
    sys.exit("no frames measured (video shorter than %d frames?)" % WARMUP)

means = dict((n, float(np.mean(times[n]))) for n in names)
total = sum(means.values())
print("\nframes measured: %d (after %d warm-up frames)" % (count, WARMUP))
print("%-12s %8s %7s" % ("stage", "ms", "share"))
for n in names:
    print("%-12s %8.1f %6.0f%%" % (n, means[n], 100.0 * means[n] / total))
print("%-12s %8.1f" % ("total", total))
print("pipeline FPS (all stages above): %.1f" % (1000.0 / total))
print("without decode:                  %.1f" % (1000.0 / (total - means["decode"])))