import numpy as np
from tracker import Tracker


def make_box(rng, cx, cy, w=60, h=80, noise=3.0):
    cx += rng.randn() * noise; cy += rng.randn() * noise
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def test_ids_survive_missed_frames():
    rng = np.random.RandomState(3)
    tr = Tracker()
    ids_seen = {}
    for t in range(60):
        boxes, cls = [], []
        # object A: moves right 6 px/frame, class 39; disappears for frames 25-29
        if not (25 <= t < 30):
            boxes.append(make_box(rng, 100 + 6 * t, 200)); cls.append(39)
        # object B: moves down 4 px/frame, class 0, appears at frame 10
        if t >= 10:
            boxes.append(make_box(rng, 500, 100 + 4 * (t - 10))); cls.append(0)
        out = tr.update(boxes, [0.9] * len(boxes), cls)
        for (tid, x1, y1, x2, y2, c, s) in out:
            ids_seen.setdefault(c, set()).add(tid)

    print("IDs seen per class:", ids_seen)
    print("tracks alive at end:", len(tr.tracks))
    assert ids_seen[39] == {1}, "object A kept ONE id through its 5 missed frames"
    assert len(ids_seen[0]) == 1, "object B has ONE id"
    assert len(tr.tracks) == 2, "no duplicate or leftover tracks"


def test_one_off_false_detection_leaves_no_ghost():
    tr = Tracker()
    out = tr.update([[0, 0, 50, 50]], [0.9], [0])  # seen once, never again
    assert out == [], "unconfirmed track must not be reported"
    for _ in range(tr.tentative_misses + 1):       # empty frames until it must die
        tr.update([], [], [])
    assert len(tr.tracks) == 0, "unconfirmed track should be dropped after its allowed misses"


if __name__ == "__main__":
    test_ids_survive_missed_frames()
    test_one_off_false_detection_leaves_no_ghost()
    print("PASS")
