import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "build"))

import numpy as np
import postprocess as ref          # your Python version, the reference
import vision_core                 # the C++ version


def compare(out, scale, pad_x, pad_y, w, h, conf=0.3, iou=0.5):
    rb, rs, rc = ref.postprocess(out, scale, pad_x, pad_y, w, h,
                                 conf_threshold=conf, iou_threshold=iou)
    cb, cs, cc = vision_core.postprocess(out, scale, pad_x, pad_y, w, h, conf, iou)
    assert rb.shape == cb.shape, "box count differs: %s vs %s" % (rb.shape, cb.shape)
    assert np.array_equal(rc, cc), "class ids differ"
    assert np.array_equal(rs, cs), "scores differ"
    diff = float(np.abs(rb - cb).max()) if len(rb) else 0.0
    assert diff <= 1e-3, "boxes differ by %g px" % diff
    return len(rb), diff


def fake_output(rng, n_boxes=60):
    out = (rng.rand(1, 84, 8400) * 0.2).astype(np.float32)         # background: low scores
    for _ in range(n_boxes):
        i, j = rng.randint(8400), rng.randint(8400)
        cx, cy = rng.uniform(50, 590, 2)
        w, h = rng.uniform(20, 200, 2)
        out[0, 0:4, i] = [cx, cy, w, h]
        out[0, 4:, i] = rng.rand(80) * 0.2
        out[0, 4 + rng.randint(80), i] = rng.choice([0.9, 0.8, 0.8, 0.5, 0.35, 0.25])   # repeats = ties
        out[0, 0:4, j] = [cx + rng.uniform(-5, 5), cy + rng.uniform(-5, 5), w, h]       # near-duplicate
        out[0, 4:, j] = out[0, 4:, i] * 0.95
    return out


# ---- Part A: random fake outputs ----
rng = np.random.RandomState(0)
kept_total, worst = 0, 0.0
for trial in range(200):
    out = fake_output(rng)
    for conf, iou in ((0.3, 0.5), (0.25, 0.3)):
        n, diff = compare(out, 0.5926, 23, 0, 1000, 1080, conf, iou)
        kept_total += n
        worst = max(worst, diff)
print("A: 400 fake outputs match, %d boxes compared, worst box difference %.2g px" % (kept_total, worst))

empty = np.zeros((1, 84, 8400), dtype=np.float32)
assert compare(empty, 0.5926, 23, 0, 1000, 1080)[0] == 0
print("A: empty output matches")

# ---- Part B: real model output ----
BACKEND = os.environ.get("BACKEND", "onnx")
MODEL = os.path.join(ROOT, "models", "yolo26n.onnx" if BACKEND == "onnx" else "yolov8n_fp16.engine")
if os.path.exists(MODEL):
    from backend import load_model
    model = load_model(BACKEND, MODEL)
    cap = vision_core.Capture(os.path.join(ROOT, "data", "test.mp4"), 640, [450, 0, 1450, 1080], True)
    cap.start()
    total, worst = 0, 0.0
    for k in range(30):
        f = cap.get(3000)
        out = model.infer(f["tensor"])
        n, diff = compare(out, f["scale"], f["pad_x"], f["pad_y"], f["view_w"], f["view_h"])
        total += n
        worst = max(worst, diff)
    cap.stop()
    print("B: 30 real frames match, %d boxes compared, worst box difference %.2g px" % (total, worst))
else:
    print("B: skipped (no model at %s)" % MODEL)
print("PASS")