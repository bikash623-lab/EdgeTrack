"""Python reference for vision_core.annotate_jpeg (the C++ version is what the server uses).

Same steps, same OpenCV calls, so the two pictures must match (tests/test_annotate.py checks it):
cut out the area the model sees, shrink it, draw a labeled box around every track, encode a JPEG.
"""
import math
import cv2
import numpy as np

COLORS = [(86, 180, 233), (115, 158, 0), (167, 121, 204), (66, 159, 230),
          (178, 114, 0), (0, 94, 213), (143, 143, 143), (55, 100, 240)]   # BGR, one per class number


def _round(v):
    return int(math.floor(v + 0.5))          # half rounds up: the C++ code does the same


def annotate(image, tracks, class_names=(), region=(0, 0, 0, 0), width=640):
    """Return the annotated picture as a (H, W, 3) uint8 array (before JPEG encoding).

    tracks: list of (id, x1, y1, x2, y2, class, score), as the tracker reports them.
    """
    rx1, ry1, rx2, ry2 = region
    if rx2 <= rx1 or ry2 <= ry1:
        rx1, ry1, rx2, ry2 = 0, 0, image.shape[1], image.shape[0]
    rx1 = max(0, min(rx1, image.shape[1] - 1))
    ry1 = max(0, min(ry1, image.shape[0] - 1))
    rx2 = max(rx1 + 1, min(rx2, image.shape[1]))
    ry2 = max(ry1 + 1, min(ry2, image.shape[0]))
    view = image[ry1:ry2, rx1:rx2]

    scale = 1.0
    if 0 < width < view.shape[1]:
        scale = float(width) / view.shape[1]
        w, h = width, max(1, _round(view.shape[0] * scale))
        small = cv2.resize(view, (w, h), interpolation=cv2.INTER_AREA)
    else:
        small = view.copy()
    h, w = small.shape[:2]

    for (tid, x1, y1, x2, y2, cls, score) in tracks:
        x1 = max(0, min(w - 1, _round((x1 - rx1) * scale)))
        y1 = max(0, min(h - 1, _round((y1 - ry1) * scale)))
        x2 = max(0, min(w - 1, _round((x2 - rx1) * scale)))
        y2 = max(0, min(h - 1, _round((y2 - ry1) * scale)))
        if x2 <= x1 or y2 <= y1:
            continue

        color = COLORS[cls % len(COLORS)]
        cv2.rectangle(small, (x1, y1), (x2, y2), color, 2)

        name = class_names[cls] if 0 <= cls < len(class_names) else str(cls)
        label = "%d %s %d%%" % (tid, name, _round(score * 100.0))
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        box_h = th + baseline + 4
        top = y1 - box_h
        if top < 0:
            top = y1
        left = min(x1, max(0, w - tw - 6))
        cv2.rectangle(small, (left, top), (left + tw + 6 - 1, top + box_h - 1), color, -1)
        cv2.putText(small, label, (left + 3, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return small


def annotate_jpeg(image, tracks, class_names=(), region=(0, 0, 0, 0), width=640, quality=80):
    ok, buf = cv2.imencode(".jpg", annotate(image, tracks, class_names, region, width),
                           [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()
