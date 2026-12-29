
"""C++ Kalman filter vs the Python original (python/kalman.py).

Runs many random sequences: some frames the object is "seen" (predict + update),
some frames it is "missed" (predict only), exactly like the tracker does.
Compares the state and the uncertainty matrix after every step.
"""
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "build"))
sys.path.insert(0, os.path.join(ROOT, "python"))

import vision_core
from kalman import box_tracker

TOL = 1e-9     # relative: |a - b| / (1 + |b|). The two use different matrix routines, so not bit-exact.
rng = np.random.RandomState(0)


def rel(a, b):
    return float(np.max(np.abs(a - b) / (1.0 + np.abs(b))))


worst_x = worst_P = 0.0
steps = 0
for dt, meas, proc in [(1.0, 8.0, 0.5), (0.5, 4.0, 2.0), (1.0, 20.0, 0.1)]:
    for trial in range(200):
        cx, cy = rng.uniform(0, 1000, 2)
        w, h = rng.uniform(20, 300, 2)
        py_kf = box_tracker(cx, cy, w, h, dt=dt, meas_noise=meas, process_noise=proc)
        cp_kf = vision_core.KalmanBox(cx, cy, w, h, dt, meas, proc)
        vel = rng.uniform(-8, 8, 2)
        for t in range(1, 80):
            py_kf.predict()
            cp_kf.predict()
            if rng.rand() < 0.75:                       # seen this frame
                z = [cx + vel[0] * t + rng.randn() * 3, cy + vel[1] * t + rng.randn() * 3,
                     w + rng.randn() * 2, h + rng.randn() * 2]
                py_kf.update(z)
                cp_kf.update(z)
            worst_x = max(worst_x, rel(cp_kf.state, py_kf.x))
            worst_P = max(worst_P, rel(cp_kf.cov, py_kf.P))
            steps += 1

print("sequences: 600, steps compared:", steps)
print("worst state difference      :", worst_x)
print("worst uncertainty difference:", worst_P)
assert worst_x < TOL and worst_P < TOL, "C++ Kalman does not match Python"
print("PASS")
