"""annotate_jpeg: the C++ picture must match the Python reference picture.

    python3 tests/test_annotate.py

The two JPEGs are decoded and compared pixel by pixel. They are not byte-identical on purpose:
the C++ and Python OpenCV may be different builds (different JPEG library), which changes JPEG
bytes slightly but not the picture.
"""
import os
import sys
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "build"))
import vision_core
from annotate import annotate, annotate_jpeg
from coco_names import COCO_NAMES

rng = np.random.RandomState(7)


def decode(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def label_strip_mask(frame_shape, tracks, region, width):
    """True where a label may be drawn. Different OpenCV versions space the font a little
    differently, so the text strip is not compared pixel by pixel (its position and color are)."""
    rx1, ry1, rx2, ry2 = region
    if rx2 <= rx1 or ry2 <= ry1:
        rx1, ry1, rx2, ry2 = 0, 0, frame_shape[1], frame_shape[0]
    rx2, ry2 = min(rx2, frame_shape[1]), min(ry2, frame_shape[0])
    scale = float(width) / (rx2 - rx1) if 0 < width < (rx2 - rx1) else 1.0
    w = width if scale < 1.0 else rx2 - rx1
    h = max(1, int(np.floor((ry2 - ry1) * scale + 0.5))) if scale < 1.0 else ry2 - ry1
    mask = np.zeros((h, w), bool)
    for (_, x1, y1, x2, y2, _, _) in tracks:
        px = max(0, min(w - 1, int(np.floor((x1 - rx1) * scale + 0.5))))     # clamped, like the drawing code
        py = max(0, min(h - 1, int(np.floor((y1 - ry1) * scale + 0.5))))
        left = max(0, min(px, w - 200))
        mask[max(0, py - 24):max(0, py + 24), max(0, left - 3):left + 200] = True
    return mask


def compare(frame, tracks, region, width, quality=80):
    ref = decode(annotate_jpeg(frame, tracks, COCO_NAMES, region, width, quality))
    got = decode(vision_core.annotate_jpeg(vision_core.frame_from_array(frame), tracks,
                                           COCO_NAMES, list(region), width, quality))
    assert ref.shape == got.shape, "size differs: %s vs %s" % (ref.shape, got.shape)
    diff = np.abs(ref.astype(int) - got.astype(int))
    diff[label_strip_mask(frame.shape, tracks, region, width)] = 0
    return ref, got, diff


# A smooth picture with some structure (a photo-like image, not pure noise)
y, x = np.mgrid[0:1080, 0:1920]
frame = np.stack([(x // 8) % 256, (y // 6) % 256, ((x + y) // 10) % 256], axis=2).astype(np.uint8)
frame = cv2.GaussianBlur(frame, (0, 0), 3)

# ---- A: a plain scene: three boxes, the model area cut out, shrunk to 640 px
tracks = [(1, 600.0, 200.0, 900.0, 500.0, 2, 0.87), (12, 1000.0, 600.0, 1100.0, 900.0, 0, 0.5),
          (7, 700.0, 10.0, 800.0, 100.0, 7, 0.333)]
ref, got, diff = compare(frame, tracks, (450, 0, 1450, 1080), 640)
assert got.shape == (691, 640, 3), got.shape
print("A: size", got.shape[1], "x", got.shape[0], " mean diff %.3f  worst %d" % (diff.mean(), diff.max()))
assert diff.mean() < 0.2 and diff.max() <= 60, "pictures differ"

# ---- B: the boxes really are drawn (not just matching each other)
plain = decode(vision_core.annotate_jpeg(vision_core.frame_from_array(frame), [], COCO_NAMES,
                                         [450, 0, 1450, 1080], 640, 80))
changed = (np.abs(plain.astype(int) - got.astype(int)).sum(axis=2) > 60)
assert changed.sum() > 800, "boxes were not drawn"
# a point on the left edge of box 1 (x = 600 -> (600 - 450) * 0.64 = 96, y = 350 * 0.64 = 224)
assert changed[224, 95:98].any(), "box edge is not where it should be"
# the label sits above box 1 (top-left corner (96, 128)): its background is the class color (car = BGR 167,121,204)
px = got[116, 98].astype(int)
assert np.abs(px - np.array([167, 121, 204])).max() < 25, "label background has the wrong color: %s" % px
print("B: boxes and label drawn,", int(changed.sum()), "changed pixels")

# ---- C: strange cases do not crash and still match: boxes outside the area, cut by its edge,
#         no tracks, region 'whole frame', no shrinking, unknown class number, tiny box
cases = {
    "outside the area": ([(1, 10.0, 10.0, 200.0, 200.0, 2, 0.9)], (450, 0, 1450, 1080), 640),
    "cut by the edge": ([(2, 400.0, 300.0, 700.0, 600.0, 2, 0.9), (3, 1300.0, 900.0, 1600.0, 1080.0, 5, 0.6)],
                        (450, 0, 1450, 1080), 640),
    "no tracks": ([], (450, 0, 1450, 1080), 640),
    "whole frame": ([(4, 100.0, 100.0, 400.0, 400.0, 0, 0.95)], (0, 0, 0, 0), 640),
    "no shrinking": ([(5, 100.0, 100.0, 400.0, 400.0, 3, 0.95)], (0, 0, 0, 0), 0),
    "wider than the frame": ([(6, 100.0, 100.0, 400.0, 400.0, 3, 0.95)], (450, 0, 1450, 1080), 5000),
    "unknown class": ([(8, 500.0, 500.0, 800.0, 800.0, 99, 0.5)], (450, 0, 1450, 1080), 640),
    "tiny box": ([(9, 600.0, 600.0, 600.5, 600.5, 2, 0.5)], (450, 0, 1450, 1080), 640),
    "box at the top": ([(10, 700.0, 0.0, 900.0, 200.0, 1, 0.7)], (450, 0, 1450, 1080), 640),
}
for name, (tr, region, width) in cases.items():
    _, _, d = compare(frame, tr, region, width)
    assert d.mean() < 0.2 and d.max() <= 60, "%s: pictures differ (%.3f, %d)" % (name, d.mean(), d.max())
print("C: %d unusual cases match" % len(cases))

# ---- D: 200 random scenes
worst_mean = worst_max = 0
for _ in range(200):
    n = rng.randint(0, 12)
    tr = []
    for k in range(n):
        x1, y1 = rng.uniform(300, 1500), rng.uniform(-50, 1050)
        tr.append((int(rng.randint(1, 500)), x1, y1, x1 + rng.uniform(5, 400), y1 + rng.uniform(5, 400),
                   int(rng.choice([0, 1, 2, 3, 5, 7])), float(rng.uniform(0.3, 1.0))))
    _, _, d = compare(frame, tr, (450, 0, 1450, 1080), int(rng.choice([320, 640, 960])))
    worst_mean, worst_max = max(worst_mean, d.mean()), max(worst_max, d.max())
assert worst_mean < 0.2 and worst_max <= 60, (worst_mean, worst_max)
print("D: 200 random scenes match (worst mean diff %.3f, worst pixel %d)" % (worst_mean, worst_max))

# ---- E: wrong input is refused with a clear message, not a crash
try:
    vision_core.annotate_jpeg(vision_core.frame_from_array(frame), [(1, 0.0, 0.0, 1.0, 1.0, 2)], COCO_NAMES)
    raise SystemExit("a track with 6 values should have been refused")
except TypeError:
    print("E: a malformed track is refused")

print("PASS")
