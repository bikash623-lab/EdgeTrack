import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))

import vision_core

VIDEO = "data/test.mp4"
CROP = [450, 0, 1450, 1080]


def run(with_original, consumer_ms, n=200):
    cap = vision_core.Capture(VIDEO, 640, CROP)
    cap.start()
    waits = []
    got = 0
    t_start = time.time()
    while got < n:
        t0 = time.time()
        f = cap.get(2000, with_original)
        waits.append((time.time() - t0) * 1000)
        if f is None:
            if cap.finished():
                break
            continue
        got += 1
        if consumer_ms:
            time.sleep(consumer_ms / 1000.0)   # pretend the model is busy
    total = time.time() - t_start
    cap.stop()
    w = waits[10:]                              # skip warm-up
    return sum(w) / len(w), got / total


print("consumer = how long the 'model' takes per frame (simulated)")
print("%-18s %-12s %-16s %s" % ("with_original", "consumer ms", "avg get() ms", "frames/s"))
for with_orig in (False, True):
    for consumer in (0, 60):
        wait, fps = run(with_orig, consumer)
        print("%-18s %-12d %-16.1f %.1f" % (with_orig, consumer, wait, fps))