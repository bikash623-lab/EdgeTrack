# EdgeTrack

Live object detection and tracking for parcel inspection. A C++ capture
pipeline feeds YOLO models, a tracker gives every object a stable ID, and a
web dashboard shows the annotated video, live counts and settings.
Built on a Mac, targeting the NVIDIA Jetson Nano.

## Features

- **Fast capture**: C++17 / OpenCV grabs frames and letterboxes them on a
  background thread, exposed to Python with pybind11.
- **Two models at once**: a COCO model for everyday objects plus a custom
  parcel model (`package`, `defective_package`). Their results are merged
  into one list.
- **Tracking**: every object keeps the same ID while it is in view
  (ByteTrack in the server; a hand-written Kalman + IoU tracker, described
  below, working in a demo).
- **Web dashboard**: live MJPEG video, objects in view, unique count,
  FPS and inference time, a "recently seen" list, and a Settings tab for
  models, confidence, IoU and ignored classes.
- **Light on resources**: live cameras only process the newest frame, and the
  video is only drawn and encoded while someone is watching.

## How the server works

```
camera / video
     │
     ▼
C++ vision_core ── read → letterbox 640×640 → newest-frame queue
     │
     ▼
server/app.py ── YOLO models → tracking → merge → draw
     │
     ├── /stream   MJPEG video
     ├── /ws       stats every 200 ms
     └── /settings models, confidence, IoU, ignored classes
     │
     ▼
web/ dashboard (browser)
```

## Project layout

| Path | What it is |
|---|---|
| `cpp_core/` | C++ capture, letterbox and frame queue, built as the Python module `vision_core` |
| `server/app.py` | FastAPI server: models, tracking, stream, stats and settings API |
| `web/` | Dashboard (`index.html`, `app.js`, `style.css`) |
| `python/` | Hand-written detection and tracking pipeline ([see below](#detection-and-tracking-pipeline-mac-working)) and `track_live.py`, a minimal capture → track loop |
| `ml_training/` | Dataset merging and training notebooks |
| `optimization/export_onnx.py` | Export YOLO weights to ONNX |
| `tools/test_video.cpp` | Camera check for the C++ capture |

Model weights (`*.pt`, `*.onnx`) and datasets are not in the repo. Put
weights in `models/`, for example `models/yolo26n.pt` and
`models/parcel_best.pt`.

## Quick start (Mac)

**1. Environment**

```bash
conda activate defect
pip install ultralytics fastapi uvicorn websockets onnxruntime opencv-python numpy pytest
```

**2. Build the C++ module**

```bash
cmake -S . -B build -DOpenCV_DIR=$CONDA_PREFIX/lib/cmake/opencv4
cmake --build build -j
```

If the build acts strangely, run `rm -rf build` and build again.

**3. Run**

```bash
./build/test_video 0          # camera check, Esc to quit
python server/app.py          # dashboard at http://localhost:8000
```

## Configuration

The server reads environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `SOURCE` | `0` | Camera index or video file path |
| `MODEL` | all | Run only `coco` or `parcel` |
| `COCO_MODEL` / `PARCEL_MODEL` | `models/yolo26n.pt` / `models/parcel_best.pt` | Weight files |
| `CONF` / `PARCEL_CONF` | `0.25` / `0.6` | Starting confidence limits |
| `DEVICE` | fastest | `cpu`, `mps` or `cuda` |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Where the server listens |

```bash
MODEL=parcel python server/app.py           # parcel model only
SOURCE=data/test.mp4 python server/app.py   # video file instead of camera
```

Changes made in the Settings tab are saved to `settings.json` and win over
`CONF` / `PARCEL_CONF`.

> **Security:** the server has no login. Keep `HOST=127.0.0.1` unless you
> are on a network you trust.

## API

| Endpoint | Returns |
|---|---|
| `GET /` | Dashboard |
| `GET /stream` | MJPEG video |
| `GET /stats` | Current stats as JSON |
| `WS /ws` | Stats every 200 ms |
| `GET` / `POST /settings` | Read or change settings |
| `POST /reset` | Restart the object count |

## Detection and tracking pipeline (Mac, working)

A hand-written post-processing and tracking stack on top of a YOLO ONNX
model. No tracking library: IoU, NMS, decode, undo-letterbox, Kalman filter
and the tracker are all in this repo (numpy only, Python 3.6 compatible so it
runs on the Jetson Nano's JetPack 4.6.1).

```
frame -> (optional crop) -> letterbox 640x640 -> YOLO (ONNX)
      -> decode -> class-aware NMS -> undo letterbox -> (add crop offset)
      -> tracker (Kalman + IoU matching) -> boxes with stable IDs
```

| File | What it does |
|---|---|
| `python/postprocess.py` | `compute_IoU`, class-aware `nms`, `decode` of raw (1, 84, 8400) output, `undo_letterbox`, and `postprocess()` that chains them |
| `python/kalman.py` | Kalman filter, box state `[cx, cy, w, h, vx, vy, vw, vh]` |
| `python/tracker.py` | Multi-object tracker: predict, match, update, ID lifecycle |
| `python/run_tracker_demo.py` | Full loop on a camera or video file, saves `runs/tracked.mp4` |
| `python/test_tracker.py` | Simulated tests for ID stability, ghosts and flicker |

### How the output is decoded

YOLO's raw output is (1, 84, 8400): 8400 candidate boxes, each with 4 box
numbers (cx, cy, w, h) and 80 class scores. There is no separate objectness
score. Decode flips it to (8400, 84), takes the best class as the confidence,
drops everything under the threshold and converts center-size boxes to
corners. NMS then removes duplicates (before undoing the letterbox, which is
cheaper). Undo-letterbox maps boxes back to the original frame:
`(x - pad_x) / scale`, `(y - pad_y) / scale`, then clip to the frame.

### Verified against Ultralytics

On a real photo (a bottle), my pipeline and Ultralytics found the same class
with nearly the same box. Scores were 0.89 and 0.906. The small gap is
expected: Ultralytics pads the image less (a "rect" letterbox), while a static
TensorRT engine needs a fixed square 640x640 input, so this project uses the
square one.

### How the tracker works

Each object has its own Kalman filter. Per frame:

1. **Predict**: every track guesses where its object is now.
2. **Match**: predicted boxes are paired with detections by IoU, best pair
   first (greedy; no scipy needed on the Nano). Cars, motorcycles, buses and
   trucks may match each other, so a flipped label does not break a track.
3. **Update**: a matched track blends the detection into its filter.
4. **Leftovers**: unmatched detections start new (hidden) tracks; unmatched
   tracks count a miss.
5. **Drop**: a track is dropped after `max_missed = 45` misses. A track that
   has not been confirmed yet survives `tentative_misses = 2` misses.
6. **Report**: only confirmed tracks (`min_hits = 3`) seen this frame are
   shown. The ID is given at confirmation time, so one-off false detections do
   not use up ID numbers. The label is the class with the highest total score.

### Results

Test clip: 1920x1080, 25 fps, 400 frames, a dense street (cars, taxis,
motorbikes, a tuk-tuk, cyclists, pedestrians) with occlusions and crossings.
Mac M1, ONNX Runtime, yolo26n. Road classes only (person, bicycle, car,
motorcycle, bus, truck).

**Detection settings (tracker v1)**

| Confidence / NMS IoU | Detections per check | IDs created | Time per frame |
|---|---|---|---|
| 0.55 / 0.25 | 5 to 11 | 40 | 35.3 ms |
| 0.40 / 0.50 | 9 to 16 | 55 | 35.4 ms |
| 0.30 / 0.50 | 12 to 22 | 63 | 35.2 ms |

- Fewer IDs here does not mean better tracking. At 0.55 the far cars and
  motorbikes are never detected, so they never get an ID.
- NMS at 0.25 deletes real cars in dense traffic: the car behind overlaps the
  car in front and is treated as a duplicate. 0.5 only removes true
  duplicates.
- Speed does not depend on these settings. The model dominates the time.
- Timing noise between identical runs was about 3 ms (35.2 to 38.5 ms), so
  differences under that are not real.

**Crop and tracker changes (confidence 0.30, NMS 0.50)**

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

### What I learned

- **Object size in the model's 640x640 input is the limit, not distance.**
  Tracking gets patchy below about 28 px in model input. A 1920-wide frame is
  shrunk by 0.333, so a car needs to be about 84 px tall in the original
  frame.
- **Letterbox scale is set by the longer side.** Cropping the shorter side
  gains nothing. Cropping the longer side gives the model more pixels per
  object, with no change in model time. This matters for a fixed camera over a
  parcel belt.
- **Crop gain was real but modest.** Objects about 20 to 25 percent smaller in
  real pixels are now tracked. The cost: anything outside the crop is
  invisible (left-sidewalk pedestrians), and objects crossing the crop edge
  appear and vanish.
- **A hidden-until-confirmed rule filters ghosts but hurts far objects.** Far
  cars flicker, so they rarely reach 3 hits in a row. Allowing 2 misses before
  confirmation helped a little.
- **The tracker's Kalman boxes coincide with the raw detections.** They do not
  loosen or smooth boxes much; the filter's value here is keeping IDs through
  short misses and occlusions.
- **Same-class-only matching causes ID resets when the label flips between
  car, truck and bus.** Matching across vehicle classes fixed the truck
  ghosts.

### Known limitations

- NMS removes duplicate boxes, not parts of one object. A very large close-up
  object (a chair) can produce several boxes.
- COCO has no class for everything: a yellow marker is detected as a
  toothbrush. A custom-trained model is needed for specific items such as
  parcels.
- Motorbike riders are often labelled person by the model.
- Weak classes (bed, phone in hand) churn IDs.
- Far, small objects flicker (see the size limit above).
- The crop is fixed; it assumes a fixed camera.
- Greedy matching is not optimal; Hungarian matching would fix rare swaps.
- Not yet done: ByteTrack-style second pass for low-confidence boxes.

### Run it

```bash
conda activate defect
cd ~/Desktop/Defect-vision

python python/test_tracker.py                      # should print PASS
python python/run_tracker_demo.py data/test.mp4    # saves runs/tracked.mp4
python python/run_tracker_demo.py 0                # webcam, q to quit
```

Settings live at the top of `run_tracker_demo.py`: `CROP = (x1, y1, x2, y2)`
or `None`, `ALLOWED` classes, and `conf_threshold` / `iou_threshold` in the
`postprocess(...)` call. At the end of a run it prints the average time per
frame, the number of IDs created and the box-height percentiles.

## Jetson Nano

The target is the original Jetson Nano (JetPack 4.6, TensorRT 8.2).

### Results (to fill in)
| Backend | Precision | Model only (GPU compute, mean) | FPS (model only) | Engine size |
|---|---|---|---|---|
| ONNX Runtime (Mac, whole pipeline) | FP32 | 35 to 37 ms | 27 to 28 | n/a |
| TensorRT (Nano, MAXN) | FP32 | 69.1 ms | 14.5 | 28 MB |
| TensorRT (Nano, MAXN) | FP16 | 50.2 ms | 19.9 | 13 MB |
| TensorRT (Nano, MAXN) | INT8 | TBD | TBD | TBD |

Same clip, same settings, same post-processing and tracker code on both
machines. Only the model backend changes.

### Connect and copy files

```bash
ssh <user>@<nano-ip>
scp models/yolov8n.onnx <user>@<nano-ip>:~/     # run on the Mac
```

### Power and monitoring

```bash
sudo nvpmodel -m 1        # 5 W, safe on micro-USB power
sudo nvpmodel -m 0        # MAXN, only with the 5 V 4 A barrel-jack supply
sudo jetson_clocks        # lock clocks at maximum (MAXN only)
tegrastats                # live RAM, GPU, temperature, power
sudo swapon /swapfile     # turn swap back on after a reboot
```

### Build a TensorRT engine

Use the barrel-jack supply (with the J48 jumper) for this.

```bash
nohup /usr/src/tensorrt/bin/trtexec --onnx=yolov8n.onnx --fp16 --workspace=512 \
  --saveEngine=yolov8n_fp16.engine > yolov8n_build.log 2>&1 &
grep -E "PASSED|FAILED|GPU Compute|\[E\]" yolov8n_build.log | tail
```

## Troubleshooting

**The camera is busy.** Another program still holds it. Stop it with
Ctrl+C (not Ctrl+Z, which only pauses it), or find it and stop it:

```bash
ps aux | grep -i -E "python|test_video" | grep -v grep
pkill -f server/app.py
```

## Roadmap

- [x] Live capture and letterbox preprocessing (C++ / pybind11)
- [x] YOLO detection and ByteTrack tracking
- [x] FastAPI server with live stream, stats and settings
- [x] Hand-written decode, NMS, Kalman filter and tracker (demo, Mac)
- [ ] Use the hand-written tracker in the server
- [ ] Jetson Nano deployment with TensorRT (FP16)
- [ ] CUDA preprocessing kernel
- [ ] Event logging: save the best crop per track ID (SQLite + gallery)
- [ ] Per-class handlers: number plates for cars, consent-based on-device
      face matching for enrolled people
- [ ] Quantization and pruning benchmarks
