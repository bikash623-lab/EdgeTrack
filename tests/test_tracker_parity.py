"""C++ tracker vs the Python tracker (python/tracker.py).

Both get exactly the same detections, frame by frame. After every frame we compare:
the reported tracks (id, class, box, score), the number of live tracks, the next ID
and the DROP events. Boxes may differ by tiny rounding (1e-6 px); IDs, classes,
counts and drops must be identical.

  A: the two scenarios from python/test_tracker.py
  B: 300 random sequences (crowds, misses, label flips, duplicate boxes, false detections)
  C: the real clip with the real model (needs the model file, like the postprocess test)
"""
import contextlib
import io
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "build"))

from tracker import Tracker as PyTracker
import vision_core

BOX_TOL = 1e-6
VEHICLE = (2, 3, 5, 7)


def run_py(tr, boxes, scores, cls):
    """Python tracker; its DROP prints are captured and parsed."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = tr.update(boxes, scores, cls)
    drops = []
    for line in buf.getvalue().splitlines():
        p = line.split()                        # DROP track 18 class 2 hits 4 missed 46
        drops.append((int(p[2]), int(p[4]), int(p[6]), int(p[8])))
    return out, drops


def compare_frame(py_tr, cp_tr, boxes, scores, cls, where):
    py_out, py_drops = run_py(py_tr, boxes, scores, cls)
    cp_out = cp_tr.update(boxes, scores, cls)
    cp_drops = cp_tr.take_drops()
    assert len(py_out) == len(cp_out), "%s: reported tracks %d vs %d" % (where, len(py_out), len(cp_out))
    worst = 0.0
    for a, b in zip(py_out, cp_out):
        assert int(a[0]) == b[0], "%s: id %s vs %s" % (where, a[0], b[0])
        assert int(a[5]) == b[5], "%s: class %s vs %s" % (where, a[5], b[5])
        worst = max(worst, max(abs(float(a[k]) - b[k]) for k in (1, 2, 3, 4, 6)))
    assert worst < BOX_TOL, "%s: boxes differ by %g" % (where, worst)
    assert len(py_tr.tracks) == cp_tr.num_tracks, "%s: live tracks %d vs %d" % (
        where, len(py_tr.tracks), cp_tr.num_tracks)
    assert py_tr.next_id == cp_tr.next_id, "%s: next id differs" % where
    assert py_drops == cp_drops, "%s: drops %s vs %s" % (where, py_drops, cp_drops)
    return worst, cp_out, len(cp_drops)


# ------------------------------------------------------------------ A: the two unit scenarios
def make_box(rng, cx, cy, w=60, h=80, noise=3.0):
    cx += rng.randn() * noise
    cy += rng.randn() * noise
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


rng = np.random.RandomState(3)
py_tr, cp_tr = PyTracker(), vision_core.Tracker(print_drops=False)
ids_seen = {}
for t in range(60):
    boxes, cls = [], []
    if not (25 <= t < 30):
        boxes.append(make_box(rng, 100 + 6 * t, 200)); cls.append(39)
    if t >= 10:
        boxes.append(make_box(rng, 500, 100 + 4 * (t - 10))); cls.append(0)
    _, out, _ = compare_frame(py_tr, cp_tr, boxes, [0.9] * len(boxes), cls, "A1 frame %d" % t)
    for o in out:
        ids_seen.setdefault(o[5], set()).add(o[0])
assert ids_seen[39] == {1} and len(ids_seen[0]) == 1 and cp_tr.num_tracks == 2
print("A: ID-stability scenario matches, one ID per object")

py_tr, cp_tr = PyTracker(), vision_core.Tracker(print_drops=False)
_, out, _ = compare_frame(py_tr, cp_tr, [[0, 0, 50, 50]], [0.9], [0], "A2 first")
assert out == []
for k in range(py_tr.tentative_misses + 1):
    compare_frame(py_tr, cp_tr, [], [], [], "A2 empty %d" % k)
assert cp_tr.num_tracks == 0
print("A: one-off false detection leaves no ghost")


# ------------------------------------------------------------------ B: random sequences
def random_sequence(rng, frames=120):
    objs = []
    for _ in range(rng.randint(3, 15)):
        objs.append(dict(
            x=rng.uniform(100, 1500), y=rng.uniform(100, 900),
            vx=rng.uniform(-8, 8), vy=rng.uniform(-6, 6),
            w=rng.uniform(30, 250), h=rng.uniform(30, 250),
            cls=int(rng.choice([0, 1, 2, 3, 5, 7])),
            start=rng.randint(0, 40), end=rng.randint(60, frames + 30),
            miss=float(rng.choice([0.0, 0.1, 0.3, 0.6]))))
    for t in range(frames):
        dets = []
        for o in objs:
            if t < o["start"] or t >= o["end"] or rng.rand() < o["miss"]:
                continue
            c = o["cls"]
            if c in VEHICLE and rng.rand() < 0.15:
                c = int(rng.choice(VEHICLE))                   # label flicker between vehicle types
            cx = o["x"] + o["vx"] * t + rng.randn() * 3
            cy = o["y"] + o["vy"] * t + rng.randn() * 3
            w = o["w"] + rng.randn() * 2
            h = o["h"] + rng.randn() * 2
            d = ([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
                 float(np.float32(rng.uniform(0.3, 0.95))), c)
            dets.append(d)
            if rng.rand() < 0.08:                              # exact duplicate box: forces IoU ties
                dets.append((list(d[0]), float(np.float32(rng.uniform(0.3, 0.95))), c))
        for _ in range(rng.randint(0, 3)):                     # false detections
            x, y = rng.uniform(0, 1800, 2)
            s = rng.uniform(15, 80)
            dets.append(([x, y, x + s, y + s], float(np.float32(rng.uniform(0.3, 0.6))),
                         int(rng.choice([0, 2, 7]))))
        order = rng.permutation(len(dets))                     # detection order must not matter for parity
        dets = [dets[i] for i in order]
        yield [d[0] for d in dets], [d[1] for d in dets], [d[2] for d in dets]


rng = np.random.RandomState(1)
worst, frames_cmp, drops_cmp, reported = 0.0, 0, 0, 0
settings = [(0.3, 45, 3, 2), (0.2, 30, 2, 1), (0.4, 10, 4, 3)]
for trial in range(300):
    iou_t, mm, mh, tm = settings[trial % len(settings)]
    py_tr = PyTracker(iou_t, mm, mh, tm)
    cp_tr = vision_core.Tracker(iou_t, mm, mh, tm, False)
    for t, (boxes, scores, cls) in enumerate(random_sequence(rng)):
        w_, out, nd = compare_frame(py_tr, cp_tr, boxes, scores, cls, "B seq %d frame %d" % (trial, t))
        worst = max(worst, w_)
        frames_cmp += 1
        drops_cmp += nd
        reported += len(out)
print("B: 300 sequences, %d frames, %d reported tracks, %d drop events all match, worst box diff %.2g px"
      % (frames_cmp, reported, drops_cmp, worst))

# ------------------------------------------------------------------ C: real clip, real model
BACKEND = os.environ.get("BACKEND", "onnx")
MODEL = os.path.join(ROOT, "models", "yolo26n.onnx" if BACKEND == "onnx" else "yolov8n_fp16.engine")
CLIP = os.path.join(ROOT, "data", "test.mp4")
CROP = [450, 0, 1450, 1080]
ALLOWED = {0, 1, 2, 3, 5, 7}
if os.path.exists(MODEL) and os.path.exists(CLIP):
    from backend import load_model
    model = load_model(BACKEND, MODEL)
    cap = vision_core.Capture(CLIP, 640, CROP, True)
    cap.start()
    py_tr, cp_tr = PyTracker(), vision_core.Tracker(print_drops=False)
    frames, drops, worst = 0, 0, 0.0
    while True:
        f = cap.get(3000)
        if f is None:
            break
        out = model.infer(f["tensor"])
        boxes, scores, cls = vision_core.postprocess(out, f["scale"], f["pad_x"], f["pad_y"],
                                                     f["view_w"], f["view_h"], 0.3, 0.5)
        keep = [j for j, c in enumerate(cls) if int(c) in ALLOWED]
        boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
        if len(boxes):
            boxes[:, [0, 2]] += f["crop_x"]
            boxes[:, [1, 3]] += f["crop_y"]
        w_, _, nd = compare_frame(py_tr, cp_tr, boxes.astype(float).tolist(), scores.astype(float).tolist(),
                                  [int(c) for c in cls], "C frame %d" % frames)
        worst = max(worst, w_)
        drops += nd
        frames += 1
    cap.stop()
    print("C: real clip, %d frames match, %d IDs created, %d drop events, worst box diff %.2g px"
          % (frames, py_tr.next_id - 1, drops, worst))
else:
    print("C: skipped (needs %s and %s)" % (MODEL, CLIP))
print("PASS")