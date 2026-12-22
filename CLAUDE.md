# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Defect-vision is a live object-detection/tracking pipeline for parcel defect inspection:

- **`cpp_core/`** — C++17 capture + preprocessing on OpenCV, exposed to Python as the pybind11 module `vision_core`.
- **`server/app.py`** — FastAPI server: pulls frames from `vision_core`, runs every available YOLO model on each frame (ByteTrack), merges the results into one list, and serves an MJPEG stream, JSON stats, a stats WebSocket and a settings API.
- **`python/track_live.py`** — minimal standalone script (OpenCV window) doing the same capture → track loop.
- **`ml_training/`** — dataset prep (`merged.py` merges two Roboflow-style YOLO datasets into `merged/` with classes `0=package`, `1=defective_package`) and training notebooks.
- **`optimization/export_onnx.py`** — exports YOLO weights to ONNX.

`data/`, `merged/`, `runs/`, `mlruns/`, `*.pt`, `*.onnx` are gitignored — model weights and datasets live locally only (e.g. `models/parcel_best.pt`).

## Build (C++ core + Python module)

Requires OpenCV (Homebrew), Python dev headers, and pybind11 (all found via `find_package`). Use the `defect` conda env.

```bash
cmake -S . -B build
cmake --build build
```

Produces `build/vision_core.cpython-*.so` (imported by Python code via `sys.path.insert(0, "build")`) and `build/test_video` (manual camera check: `./build/test_video [camera_index]`, Esc to quit).

There is no automated test suite yet.

## Run the server

```bash
python server/app.py
```

Env vars: `SOURCE` (camera index or video path, default `0`), `MODEL` (`coco`|`parcel`, runs only that model; default is all), `COCO_MODEL`/`PARCEL_MODEL` (weight paths, default `models/yolo26n.pt` / `models/parcel_best.pt`), `CONF` (default `0.25`), `PARCEL_CONF` (parcel model's starting limit, default `0.6`), `DEVICE` (`cpu`|`mps`|`cuda`, default fastest available), `HOST` (default `127.0.0.1` — the server has no auth, so only use `0.0.0.0` on a trusted network), `PORT` (default `8000`). Models whose file is missing are skipped. The Settings tab (models to run, confidence, IoU, ignored classes) saves to `settings.json`, which overrides `CONF`/`PARCEL_CONF` once it exists. `web/index.html` is served at `/` if present, otherwise a minimal fallback page.

Endpoints: `GET /stream` (MJPEG), `GET /stats`, `GET /settings`, `POST /settings`, `POST /reset` (restart the object count), `WS /ws` (stats every 200 ms). Frames are only drawn and JPEG-encoded while at least one `/stream` client is connected.

## Architecture (cpp_core)

- **`FrameSource`** (`frame_source.hpp`) — abstract `read(Frame&)`; `Frame` = image + id + timestamp.
- **`VideoSource`** (`video_source.{hpp,cpp}`) — `cv::VideoCapture` over a camera index (AVFoundation) or a file path; retries a failed read up to ~10×50 ms.
- **`LetterboxPreprocessor`** (`preprocessor.{hpp,cpp}`) — aspect-preserving resize into a `size×size` gray (114) canvas; exposes `scale()/padX()/padY()` for mapping boxes back. The older `Resize/Normalize/Denoise/Edge` preprocessors are still there but unused.
- **`FrameQueue<T>` / `CaptureRunner`** (`capture_runner.{hpp,cpp}`) — background thread: read → letterbox → bounded queue. Live cameras keep only the newest frame (size 1, drop-oldest); video files use size 4 and block the producer so no frame is lost. `get(timeoutMs)` returns `std::optional<ProcessedFrame>`; `finished()` is true once the source is exhausted and the queue drained. `start()` is a no-op if already started; a runner cannot be restarted after `stop()`.
- **`bindings.cpp`** — exposes `vision_core.Capture(camera:int | path:str, size=640)` with `start/stop/finished/get(timeout_ms)`; `get` releases the GIL while waiting and returns a dict (`image` as HxWx3 uint8 NumPy, `id`, `timestamp`, `orig_w`, `orig_h`, `scale`, `pad_x`, `pad_y`) or `None`.
