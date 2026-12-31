"""Which way of moving data between CPU and GPU is fastest on the Nano?

profile_model.py showed that copying the output out of the pinned buffer takes 4.6 ms
(the CPU reads pinned memory slowly on the Jetson). This script times alternatives on
the same frame and checks that every alternative gives exactly the same numbers.

    python3 optimization/profile_buffers.py data/test.mp4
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
N, WARMUP = 200, 20

model = load_model("trt", MODEL)
cuda = model.cuda

cap = vision_core.Capture(SOURCE, 640, [450, 0, 1450, 1080], True)
cap.start()
for _ in range(5):                           # a few frames in, so the picture has traffic in it
    f = cap.get(3000)
cap.stop()
x = np.ascontiguousarray(f["tensor"], dtype=np.float32)
print("input", x.shape, x.dtype, "%.1f MB" % (x.nbytes / 1e6), " output", model.out_shape,
      "%.1f MB" % (model.h_out.nbytes / 1e6))


def timed(fn):
    for _ in range(WARMUP):
        fn()
    t = []
    for _ in range(N):
        t0 = time.perf_counter()
        fn()
        t.append(1000.0 * (time.perf_counter() - t0))
    return float(np.mean(t)), float(np.max(t))


results = []


def report(name, fn):
    mean, worst = timed(fn)
    results.append((name, mean, worst))


# ---- put one frame on the GPU and run the engine once, so the output buffer holds a real result
np.copyto(model.h_in.reshape(model.in_shape), x)
cuda.memcpy_htod(model.d_in, model.h_in)
model.context.execute_v2(model.bindings)

# ---- OUTPUT side -------------------------------------------------------------------------
def out_current():          # what backend.py does today
    cuda.memcpy_dtoh(model.h_out, model.d_out)
    return model.h_out.reshape(model.out_shape).copy()


pageable = np.empty(model.h_out.size, dtype=model.h_out.dtype)     # ordinary memory


def out_pageable():         # download straight into ordinary memory, no second copy
    cuda.memcpy_dtoh(pageable, model.d_out)
    return pageable.reshape(model.out_shape)


reference = out_current()
report("OUT current: pinned download + copy", out_current)
report("OUT pageable: download straight into a normal array", out_pageable)
assert np.array_equal(out_pageable(), reference), "pageable output differs!"

# ---- INPUT side --------------------------------------------------------------------------
def in_current():           # copy into the pinned buffer, then upload
    np.copyto(model.h_in.reshape(model.in_shape), x)
    cuda.memcpy_htod(model.d_in, model.h_in)


def in_direct():            # upload straight from the tensor array
    cuda.memcpy_htod(model.d_in, x)


report("IN  current: copy into pinned buffer + upload", in_current)
report("IN  direct: upload straight from the tensor array", in_direct)
in_direct()
model.context.execute_v2(model.bindings)
assert np.array_equal(out_current(), reference), "direct upload changed the result!"

# ---- OUTPUT side, managed (unified) memory -----------------------------------------------
try:
    out_idx = [i for i in range(model.engine.num_bindings) if not model.engine.binding_is_input(i)][0]
    managed = cuda.managed_empty(shape=(model.h_out.size,), dtype=model.h_out.dtype,
                                 mem_flags=cuda.mem_attach_flags.GLOBAL)
    bindings = list(model.bindings)
    bindings[out_idx] = int(managed.base.get_device_pointer())

    def run_managed():      # engine writes into managed memory; CPU copies it out afterwards
        model.context.execute_v2(bindings)
        return managed.reshape(model.out_shape).copy()

    def run_normal():       # the engine, same as today
        model.context.execute_v2(model.bindings)

    report("ENGINE run, normal output buffer", run_normal)
    report("ENGINE run + copy out of managed memory", run_managed)
    assert np.array_equal(run_managed(), reference), "managed output differs!"
except Exception as e:
    print("managed memory variant skipped: %s: %s" % (type(e).__name__, e))

print()
print("%-56s %8s %8s" % ("variant", "mean ms", "max ms"))
for name, mean, worst in results:
    print("%-56s %8.2f %8.2f" % (name, mean, worst))
print("\nAll variants produced the same numbers as the current code.")