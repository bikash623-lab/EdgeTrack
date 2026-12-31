"""The whole fast pipeline, end to end, without a window.

    C++ capture thread -> model (Python call) -> C++ postprocess -> C++ tracker -> C++ best crops

    BACKEND=trt python3 python/run_pipeline.py data/test.mp4        # Nano
    python3 python/run_pipeline.py data/test.mp4                    # Mac (ONNX Runtime)

For every tracked object it keeps the best picture seen and saves it when the track ends:
    out/crops/<class name>/id_<number>.jpg    and a list in out/crops/crops.csv

Settings (environment variables): BACKEND (onnx|trt), MODEL (path), OUT (folder),
CROP ("x1,y1,x2,y2" or "none"), SHARP_K (sharpness weight, 0 = off).
"""
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "build"))

from backend import load_model
from coco_names import COCO_NAMES
import vision_core

BACKEND = os.environ.get("BACKEND", "onnx")
MODEL = os.environ.get("MODEL", os.path.join(
    ROOT, "models", "yolo26n.onnx" if BACKEND == "onnx" else "yolov8n_fp16.engine"))
SOURCE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "test.mp4")
OUT = os.environ.get("OUT", os.path.join(ROOT, "out", "crops"))
crop_text = os.environ.get("CROP", "450,0,1450,1080")
CROP = [] if crop_text.lower() == "none" else [int(v) for v in crop_text.split(",")]
ALLOWED = {0, 1, 2, 3, 5, 7}             # person, bicycle, car, motorcycle, bus, truck
CONF, IOU = 0.3, 0.5
SHARP_K = float(os.environ.get("SHARP_K", "50"))   # 0 = ignore sharpness when picking the best crop

print("BACKEND:", BACKEND, "MODEL:", MODEL)
model = load_model(BACKEND, MODEL)
cap = vision_core.Capture(int(SOURCE) if SOURCE.isdigit() else SOURCE, 640, CROP, True)
cap.start()
tracker = vision_core.Tracker(print_drops=False)        # we collect the drops ourselves
store = vision_core.BestCropStore(OUT, CROP if CROP else [0, 0, 0, 0], COCO_NAMES, SHARP_K)

WARMUP = 10                                  # first frames are slower (engine start-up): not counted
STAGES = ["capture wait", "model", "postprocess", "tracker", "best crops: update", "best crops: save"]
spent = dict((name, 0.0) for name in STAGES)
frames, saved = 0, []
t_start = time.perf_counter()
t_measure = None
now = time.perf_counter
try:
    while True:
        t0 = now()
        f = cap.get(2000)
        if f is None:
            if cap.finished():
                break
            continue
        if frames == WARMUP:
            t_measure = t0
        t1 = now()

        out = model.infer(f["tensor"])
        t2 = now()
        boxes, scores, class_ids = vision_core.postprocess(
            out, f["scale"], f["pad_x"], f["pad_y"], f["view_w"], f["view_h"], CONF, IOU)
        keep = [j for j, c in enumerate(class_ids) if int(c) in ALLOWED]
        boxes, scores, class_ids = boxes[keep], scores[keep], class_ids[keep]
        if len(boxes):
            boxes[:, [0, 2]] += f["crop_x"]              # back to full-frame pixels
            boxes[:, [1, 3]] += f["crop_y"]

        t3 = now()

        tracks = tracker.update(boxes, scores, class_ids)
        t4 = now()

        store.update(f["frame"], tracks)                 # keep the best picture of each track
        t5 = now()
        for drop in tracker.take_drops():                # (track id, class, hits, missed)
            path = store.finish(drop[0])                 # the track ended: save its best picture
            if path:
                saved.append(path)
        t6 = now()

        if frames >= WARMUP:
            for name, dt in zip(STAGES, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5)):
                spent[name] += dt
        frames += 1
except KeyboardInterrupt:
    print("stopped")
finally:
    cap.stop()

saved += store.finish_all()                              # tracks still alive at the end
elapsed = time.perf_counter() - t_start

by_class = {}
for p in saved:
    name = os.path.basename(os.path.dirname(p))
    by_class[name] = by_class.get(name, 0) + 1
measured = frames - WARMUP
print("frames: %d in %.1f s" % (frames, elapsed))
if measured > 0 and t_measure is not None:
    loop_seconds = time.perf_counter() - t_measure
    print("\nafter %d warm-up frames, %d frames measured" % (WARMUP, measured))
    print("%-22s %8s" % ("stage", "ms"))
    for name in STAGES:
        print("%-22s %8.1f" % (name, 1000.0 * spent[name] / measured))
    print("%-22s %8.1f" % ("total of the above", 1000.0 * sum(spent.values()) / measured))
    print("whole loop: %.1f ms per frame = %.1f FPS\n" % (1000.0 * loop_seconds / measured, measured / loop_seconds))
print("IDs created: %d, crops saved: %d" % (tracker.next_id - 1, len(saved)))
for name in sorted(by_class):
    print("  %-14s %d" % (name, by_class[name]))
print("saved in", OUT)
