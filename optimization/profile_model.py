"""Where do the ~58 ms of the model stage go?  (Jetson Nano, TensorRT)

The model stage in benchmark.py is one call, model.infer(x). Inside it are five steps.
This script times each one separately, on real frames from the clip, so we know what
is worth optimizing before changing anything.

    BACKEND=trt python3 optimization/profile_model.py data/test.mp4
"""
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "build"))

from backend import load_model
import vision_core

SOURCE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "test.mp4")
MODEL = os.environ.get("MODEL", os.path.join(ROOT, "models", "yolov8n_fp16.engine"))
CROP = [450, 0, 1450, 1080]
N, WARMUP = 100, 10

model = load_model("trt", MODEL)
cap = vision_core.Capture(SOURCE, 640, CROP, True)
cap.start()

steps = ["get() wait + copy", "1 copy into pinned input buffer", "2 upload CPU -> GPU",
         "3 run the engine on the GPU", "4 download GPU -> CPU", "5 reshape + copy output",
         "sum of 1-5", "model.infer(x) as one call"]
times = dict((s, []) for s in steps)

for i in range(WARMUP + N):
    t0 = time.perf_counter()
    f = cap.get(3000)
    if f is None:
        break
    x = f["tensor"]
    t1 = time.perf_counter()

    # the same five steps that model.infer() does, one by one
    np.copyto(model.h_in.reshape(model.in_shape), x)
    t2 = time.perf_counter()
    model.cuda.memcpy_htod(model.d_in, model.h_in)
    t3 = time.perf_counter()
    model.context.execute_v2(model.bindings)
    t4 = time.perf_counter()
    model.cuda.memcpy_dtoh(model.h_out, model.d_out)
    t5 = time.perf_counter()
    out = model.h_out.reshape(model.out_shape).copy()
    t6 = time.perf_counter()

    model.infer(x)                                  # cross-check: the normal call on the same input
    t7 = time.perf_counter()

    if i >= WARMUP:
        vals = [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, t6 - t1, t7 - t6]
        for s, v in zip(steps, vals):
            times[s].append(1000.0 * v)

cap.stop()
print("frames measured: %d (after %d warm-up)" % (len(times[steps[0]]), WARMUP))
print("%-36s %8s %8s" % ("step", "mean ms", "max ms"))
for s in steps:
    v = times[s]
    print("%-36s %8.2f %8.2f" % (s, np.mean(v), np.max(v)))
print("(trtexec GPU compute for this engine was 50.2 ms)")