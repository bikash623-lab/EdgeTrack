"""Best-crop store: picks the right frame, cuts the right pixels, writes the files.

Uses a made-up frame whose pixel values depend on their position, so a crop can be
checked pixel for pixel.
"""
import os
import shutil
import sys
import tempfile
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "build"))
sys.path.insert(0, os.path.join(ROOT, "python"))

import vision_core
from coco_names import COCO_NAMES

H, W = 600, 1000
ys, xs = np.mgrid[0:H, 0:W]
picture = np.stack([xs % 256, ys % 256, (xs + ys) % 256], axis=2).astype(np.uint8)
REGION = [100, 0, 900, 600]            # the area the model sees (x1, y1, x2, y2)

out_dir = tempfile.mkdtemp()
try:
    store = vision_core.BestCropStore(out_dir, REGION, COCO_NAMES, 0.0)   # 0.0 = sharpness off for these checks

    def frame(k):
        return vision_core.frame_from_array(picture, k, 10.0 + k)

    # track 7 (car): the box grows, then shrinks. Best = confidence * sqrt(area) -> frame 2.
    car = [
        (0, [200, 200, 260, 260], 0.50),    # 60 px   -> 0.50 * 60  = 30
        (1, [200, 200, 300, 300], 0.60),    # 100 px  -> 0.60 * 100 = 60
        (2, [200, 200, 360, 360], 0.90),    # 160 px  -> 0.90 * 160 = 144   <- best
        (3, [200, 200, 330, 330], 0.95),    # 130 px  -> 0.95 * 130 = 123.5
        (4, [200, 200, 280, 280], 0.99),    # 80 px   -> 0.99 * 80  = 79
    ]
    # track 8 (person): frame 0 is bigger and more sure, but touches the left edge of the view
    # (x1 = 100 = region edge), so it counts half: 0.9*200*0.5 = 90. Frame 1: 0.9*173.2 = 155.9.
    person = [
        (0, [100, 50, 300, 250], 0.90),
        (1, [150, 50, 300, 250], 0.90),     # <- best
    ]
    for k in range(5):
        tracks = []
        for (f, box, score) in car:
            if f == k:
                tracks.append((7, box[0], box[1], box[2], box[3], 2, score))
        for (f, box, score) in person:
            if f == k:
                tracks.append((8, box[0], box[1], box[2], box[3], 0, score))
        if k == 3:       # track 9: a box that hangs over the picture edge, fractional numbers
            tracks.append((9, 950.2, 550.7, 1100.0, 700.0, 0, 0.8))
        store.update(frame(k), tracks)

    assert len(store) == 3, "three tracks expected, got %d" % len(store)

    info = store.info(7)
    assert info["frame"] == 2 and info["seen"] == 5 and info["class_id"] == 2, info
    assert np.array_equal(store.best_crop(7), picture[200:360, 200:360]), "car crop pixels differ"

    info = store.info(8)
    assert info["frame"] == 1, "edge-cut box should lose: %s" % info
    assert np.array_equal(store.best_crop(8), picture[50:250, 150:300]), "person crop pixels differ"

    info = store.info(9)
    assert info["seen"] == 1
    assert np.array_equal(store.best_crop(9), picture[550:600, 950:1000]), "clipped crop pixels differ"
    assert store.info(99) is None and store.best_crop(99) is None
    print("picks the right frame and the right pixels (growing box, edge penalty, clipping)")

    # ---- save to disk
    car_path = store.finish(7)
    assert car_path.endswith("car/id_7.jpg") and os.path.exists(car_path), car_path
    assert cv2.imread(car_path).shape == (160, 160, 3)
    assert store.finish(7) == "", "a finished track is forgotten"
    rest = store.finish_all()
    assert len(rest) == 2 and all(os.path.exists(p) for p in rest), rest
    assert any("/person/" in p for p in rest)
    assert len(store) == 0

    with open(os.path.join(out_dir, "crops.csv")) as f:
        lines = f.read().strip().splitlines()
    assert lines[0].startswith("track_id,class,seen"), lines[0]
    assert "best_sharpness" in lines[0], lines[0]
    assert len(lines) == 4, "header + 3 crops, got %d lines" % len(lines)
    assert lines[1].split(",")[:3] == ["7", "car", "5"], lines[1]
    print("wrote %d JPEGs and crops.csv (%d lines)" % (3, len(lines)))

    # a second store in the same folder appends and does not repeat the header
    store2 = vision_core.BestCropStore(out_dir, REGION, COCO_NAMES)
    store2.update(frame(0), [(1, 200, 200, 300, 300, 2, 0.9)])
    store2.finish_all()
    with open(os.path.join(out_dir, "crops.csv")) as f:
        lines = f.read().strip().splitlines()
    assert len(lines) == 5 and sum(1 for l in lines if l.startswith("track_id")) == 1
    print("a second store appends to the same csv")

    # ---- sharpness: a blurry frame with a slightly higher score must lose to a sharp frame
    noise = np.random.RandomState(0).randint(0, 256, (H, W, 3)).astype(np.uint8)    # very detailed
    blurry = cv2.GaussianBlur(noise, (0, 0), 4)
    box = [300, 200, 420, 320]

    def run(k):
        st = vision_core.BestCropStore(os.path.join(out_dir, "sharp_%g" % k), REGION, COCO_NAMES, k)
        st.update(vision_core.frame_from_array(blurry, 0, 0.0), [(1, box[0], box[1], box[2], box[3], 2, 0.95)])
        st.update(vision_core.frame_from_array(noise, 1, 1.0), [(1, box[0], box[1], box[2], box[3], 2, 0.90)])
        return st.info(1)

    off, on = run(0.0), run(50.0)
    assert off["frame"] == 0, "without sharpness the higher score wins: %s" % off
    assert on["frame"] == 1, "with sharpness the sharp frame must win: %s" % on
    assert on["sharpness"] > 100, on
    print("sharpness: a sharp frame beats a blurry one with a higher score (sharpness %.0f)" % on["sharpness"])
finally:
    shutil.rmtree(out_dir, ignore_errors=True)
print("PASS")
