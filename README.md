## Detection and tracking pipeline (Mac, working)

A hand-written post-processing and tracking stack on top of a YOLO ONNX model.
No tracking library: IoU, NMS, decode, undo-letterbox, Kalman filter and the
tracker are all in this repo (`numpy` only, Python 3.6 compatible so it runs on
the Jetson Nano's JetPack 4.6.1).

```
frame -> (optional crop) -> letterbox 640x640 -> YOLO (ONNX)
      -> decode -> class-aware NMS -> undo letterbox -> (add crop offset)
      -> tracker (Kalman + IoU matching) -> boxes with stable IDs
```

| File | What it does |
|---|---|
| `python/postprocess.py` | `compute_IoU`, class-aware `nms`, `decode` of raw `(1, 84, 8400)` output, `undo_letterbox`, and `postprocess()` that chains them |
| `python/kalman.py` | Kalman filter, box state `[cx, cy, w, h, vx, vy, vw, vh]` |
| `python/tracker.py` | Multi-object tracker: predict, match, update, ID lifecycle |
| `python/backend.py` | One `infer(x)` call for two backends: ONNX Runtime (Mac) and a TensorRT engine (Jetson) |
| `python/run_tracker_demo.py` | Full loop on a camera or video file, saves `runs/tracked.mp4` |
| `optimization/benchmark.py` | Times decode, preprocess, model, postprocess and tracker separately |
| `python/test_tracker.py` | Simulated tests for ID stability, ghosts and flicker |

### How the output is decoded

YOLO's raw output is `(1, 84, 8400)`: 8400 candidate boxes, each with 4 box
numbers (cx, cy, w, h) and 80 class scores. There is no separate objectness
score. Decode flips it to `(8400, 84)`, takes the best class as the confidence,
drops everything under the threshold and converts center-size boxes to corners.
NMS then removes duplicates (before undoing the letterbox, which is cheaper).
Undo-letterbox maps boxes back to the original frame: `(x - pad_x) / scale`,
`(y - pad_y) / scale`, then clip to the frame.

### Verified against Ultralytics

On a real photo (a bottle), my pipeline and Ultralytics found the same class
with nearly the same box. Scores were 0.89 and 0.906. The small gap is expected:
Ultralytics pads the image less (a "rect" letterbox), while a static TensorRT
engine needs a fixed square 640x640 input, so this project uses the square one.

### How the tracker works

Each object has its own Kalman filter. Per frame:

1. **Predict:** every track guesses where its object is now.
2. **Match:** predicted boxes are paired with detections by IoU, best pair
   first (greedy; no scipy needed on the Nano). Cars, motorcycles, buses and
   trucks may match each other, so a flipped label does not break a track.
3. **Update:** a matched track blends the detection into its filter.
4. **Leftovers:** unmatched detections start new (hidden) tracks; unmatched
   tracks count a miss.
5. **Drop:** a track is dropped after `max_missed = 45` misses. A track that
   has not been confirmed yet survives `tentative_misses = 2` misses.
6. **Report:** only confirmed tracks (`min_hits = 3`) seen this frame are
   shown. The ID is given at confirmation time, so one-off false detections do
   not use up ID numbers. The label is the class with the highest total score.

## Results

Test clip: 1920x1080, 25 fps, 400 frames, a dense street (cars, taxis,
motorbikes, a tuk-tuk, cyclists, pedestrians) with occlusions and crossings.
Mac M1, ONNX Runtime, `yolo26n`. Road classes only (person, bicycle, car,
motorcycle, bus, truck).

### Detection settings (tracker v1)

| Confidence / NMS IoU | Detections per check | IDs created | Time per frame |
|---|---|---|---|
| 0.55 / 0.25 | 5 to 11 | 40 | 35.3 ms |
| 0.40 / 0.50 | 9 to 16 | 55 | 35.4 ms |
| 0.30 / 0.50 | 12 to 22 | 63 | 35.2 ms |

- Fewer IDs here does **not** mean better tracking. At 0.55 the far cars and
  motorbikes are never detected, so they never get an ID.
- NMS at 0.25 deletes real cars in dense traffic: the car behind overlaps the
  car in front and is treated as a duplicate. 0.5 only removes true duplicates.
- Speed does not depend on these settings. The model dominates the time.
- Timing noise between identical runs was about 3 ms (35.2 to 38.5 ms), so
  differences under that are not real.

### Crop and tracker changes (confidence 0.30, NMS 0.50)

| Version | IDs | Tracks with under 10 hits | Smallest / 5% / median box in model-input px | Time |
|---|---|---|---|---|
| No crop, tracker v1 | 63 | 6 | 15 / 28 / 50 | 35.2 ms |
| Crop to the road (1000x1080), tracker v1 | 69 | 15 | 20 / 41 / 69 | 36.2 ms |
| Crop, tracker v2 (cross-class match, 2 tentative misses, class vote) | 67 | 13 | 20 / 41 / 69 | 37.3 ms |

Box sizes in the original 1080p frame (model-input size divided by the
letterbox scale, 0.333 without crop and 0.593 with it):

| | Smallest | 5% | Median |
|---|---|---|---|
| No crop | 45 px | 84 px | 150 px |
| Crop | 34 px | 69 px | 116 px |

## What I learned

- **Object size in the model's 640x640 input is the limit, not distance.**
  Tracking gets patchy below about 28 px in model input. A 1920-wide frame is
  shrunk by 0.333, so a car needs to be about 84 px tall in the original frame.
- **Letterbox scale is set by the longer side.** Cropping the shorter side
  gains nothing. Cropping the longer side gives the model more pixels per
  object, with no change in model time. This matters for a fixed camera over a
  parcel belt.
- **Crop gain was real but modest.** Objects about 20 to 25 percent smaller in
  real pixels are now tracked. The cost: anything outside the crop is invisible
  (left-sidewalk pedestrians), and objects crossing the crop edge appear and
  vanish.
- **A hidden-until-confirmed rule filters ghosts but hurts far objects.**
  Far cars flicker, so they rarely reach 3 hits in a row. Allowing 2 misses
  before confirmation helped a little.
- **The tracker's Kalman boxes coincide with the raw detections.** They do not
  loosen or smooth boxes much; the filter's value here is keeping IDs through
  short misses and occlusions.
- **Same-class-only matching causes ID resets** when the label flips between
  car, truck and bus. Matching across vehicle classes fixed the truck ghosts.

## Known limitations

- NMS removes duplicate boxes, not parts of one object. A very large close-up
  object (a chair) can produce several boxes.
- COCO has no class for everything: a yellow marker is detected as a
  toothbrush. A custom-trained model is needed for specific items such as
  parcels.
- Motorbike riders are often labelled `person` by the model.
- Weak classes (bed, phone in hand) churn IDs.
- Far, small objects flicker (see the size limit above).
- The crop is fixed; it assumes a fixed camera.
- Greedy matching is not optimal; Hungarian matching would fix rare swaps.
- Not yet done: ByteTrack-style second pass for low-confidence boxes.

## Run it

```bash
conda activate defect
cd ~/Desktop/Defect-vision

python python/test_tracker.py                      # should print PASS
python python/run_tracker_demo.py data/test.mp4    # saves runs/tracked.mp4
python python/run_tracker_demo.py 0                # webcam, q to quit
python optimization/benchmark.py data/test.mp4     # per-stage timing

# Jetson Nano (over SSH, no monitor): TensorRT engine, no window
SHOW=0 BACKEND=trt python3 python/run_tracker_demo.py data/test.mp4
BACKEND=trt python3 optimization/benchmark.py data/test.mp4
```

Settings live at the top of `run_tracker_demo.py`: `CROP = (x1, y1, x2, y2)`
or `None`, `ALLOWED` classes, and `conf_threshold` / `iou_threshold` in the
`postprocess(...)` call. At the end of a run it prints the average time per
frame, the number of IDs created and the box-height percentiles.

## Running on the Jetson Nano

Setup: Jetson Nano 4 GB, JetPack 4.6.1 (Python 3.6.9, TensorRT 8.2.1), full-speed
power mode (`sudo nvpmodel -m 0`, `sudo jetson_clocks`), 5V 4A barrel-jack supply.
Extra package: `pycuda`.

The ONNX file is only the input to the build. The engine is built on the Nano
itself (an engine only works on the GPU and TensorRT version it was built for)
and is what the pipeline loads at run time:

```bash
/usr/src/tensorrt/bin/trtexec --onnx=yolov8n.onnx --fp16 --workspace=512 \
  --saveEngine=yolov8n_fp16.engine
```

`backend.py` hides the difference between the two runners behind one call,
`model.infer(x)`, so letterbox, postprocess and tracker are the same code on
both machines. Switch with `BACKEND=onnx` or `BACKEND=trt`.

### Model only (TensorRT, `trtexec` GPU compute, mean)

| Precision | Time | FPS | Engine size |
|---|---|---|---|
| FP32 | 69.1 ms | 14.5 | 28 MB |
| FP16 | 50.2 ms | 19.9 | 13 MB |
| INT8 | TBD | TBD | TBD |

FP16 is about 1.4x faster than FP32 and half the file size.

### Full pipeline, per stage (same clip, crop on, 100 frames after warm-up)

| Stage | Mac (ms) | Nano, first run (ms) | Nano, optimized (ms) |
|---|---|---|---|
| decode | 3.1 | 12.4 | 12.1 |
| preprocess | 3.6 | 13.6 | 13.5 |
| model | 32.3 | 61.0 | 59.1 |
| postprocess | 2.0 | 22.6 | 13.1 |
| tracker | 1.5 | 24.4 | 8.7 |
| **total** | **42.6** | **134.0** | **106.5** |
| FPS | 23.5 | 7.5 | 9.4 |

The Mac ran `yolo26n` through ONNX Runtime. The Nano ran `yolov8n` FP16 through
TensorRT. Different models find different numbers of objects, so the Python
stages (postprocess, tracker) are not a pure CPU-speed comparison.

### How the speed-up was found

1. **Measure first.** The benchmark split the 134 ms into stages. On the Mac the
   model is 76% of the time, but on the Nano it is only 45%: the CPU stages
   (about 73 ms) mattered more than the GPU.
2. **Profile the slow stages** with `cProfile`. `compute_IoU` was called
   222,482 times in 110 frames, about 2,000 times per frame, each a tiny Python
   calculation. That was about 60% of the time in NMS and the tracker.
3. **Vectorize.** An `iou_matrix` function computes all IoUs in one NumPy call.
   The tracker matches with it, and NMS compares the current box against all
   remaining boxes at once. Tracker 24.4 to 8.7 ms, postprocess 22.6 to 13.1 ms.
   Tracking results are identical (same drops, same IDs on the test clip).
4. **A change that backfired.** Returning the model output without copying it
   out of the page-locked transfer buffer saved 4 ms in the model stage but made
   postprocess 24 ms slower (22.6 to 46.2 ms) with no code change there. A likely
   explanation is that the CPU reads that memory slowly on the Jetson. Restoring
   the copy fixed it. Lesson: measure every change.

### Next steps

- Overlap stages: decode and CPU work for one frame while the GPU runs the
  previous one. The speed would then be set by the slowest stage (the model).
- Read video frames in a separate thread (up to about 12 ms).
- Faster preprocess: a single fused call first, later a CUDA kernel that
  letterboxes and normalizes on the GPU and copies only a uint8 image.
- INT8 and smaller input sizes, measured with `trtexec` before spending time on
  calibration.
- Fine-tuned parcel model through the same pipeline.