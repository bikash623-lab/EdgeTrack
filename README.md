EdgeTrack

Real-time object detection and tracking on a Jetson Nano, with a hand-written C++ video pipeline and a TensorRT FP16 model. It runs the same code on a Mac (ONNX Runtime) and on the Nano (TensorRT), and every optimization in it was measured before and after.

Headline result (Jetson Nano 4 GB, 1080p clip, YOLOv8n FP16): 134 ms per frame (7.5 FPS) at the first working version, 75 ms per frame (13.3 FPS) now, with identical tracking output.

Contents
  - How it works
  - Project layout
  - Results
  - How the speed-up was found
  - Tracking quality
  - Correctness: parity tests
  - Build and run
  - Lessons learned
  - Known limitations
  - Roadmap

How it works
The design goal: everything is C++ except the neural network call and the web layer. Python only calls the model and serves the web page.

 C++ capture thread                         Python            C++
 ------------------------------------      ----------      ---------------------------
 decode -> crop -> letterbox 640x640  ->    model call  ->  decode -> NMS -> undo letterbox
 -> BGR to RGB, /255, CHW float tensor      (TensorRT)      -> tracker (Kalman + IoU)

 Step	                              Where it runs today	                     Notes
Video decode,crop,letterbox	C++   (vision_core,own thread)	      Hidden behind the model time

BGR to RGB, divide by 255,        C++, same thread                Bit-identical to the NumPy version channel-first

Model	                            Python (backend.py)	            ONNX Runtime on Mac,
                                                                  TensorRT engine on Jetson. The result is downloaded into normal memory (see lessons)   

Decode, class-aware NMS,          C++                             Bit-identical to the Python reference
undo letterbox	

Kalman filter and tracker	        C++                             Same IDs, classes and drops as the Python reference

Web server and UI	              Python (FastAPI) + HTML/JS/CSS	

Details that matter:

- Letterbox. The frame is scaled by min(640/w, 640/h), centered and padded with grey (114) to a square 640x640 input, because a static TensorRT engine needs a fixed shape. An optional fixed crop (for a fixed camera) is applied first.
- Model output. (1, 84, 8400): 8400 candidate boxes, each with 4 box numbers (cx, cy, w, h) and 80 class scores. There is no separate objectness score. Decode takes the best class per candidate as the confidence, drops everything under the threshold and converts boxes to corners. NMS removes duplicates before the letterbox is undone (cheaper). Undo-letterbox maps boxes back to the original frame: (x - pad) / scale, then clips.
- Capture thread. For a live camera the queue holds one frame and drops the oldest. For a file the queue holds four and the producer waits, so no frame is lost.
- Tracker. Each object has its own Kalman filter (state [cx, cy, w, h, vx, vy, vw, vh]). Per frame: predict, match by IoU (greedy, best pair first; cars, motorcycles, buses and trucks may match each other so a flipped label does not break a track), update, start new hidden tracks, drop old ones, report confirmed tracks. An ID is given only when a track is confirmed (min_hits = 3), so one-off false detections do not use up IDs. The label is the class with the highest total score.

Project layout:
cpp_core/             C++ pipeline, built as the Python module `vision_core` (pybind11)
  video_source.*      camera or file input (V4L2 on Linux, AVFoundation on macOS)
  preprocessor.*      crop and letterbox (OpenCV)
  preprocess_cpu.*    BGR -> RGB float tensor (1x3x640x640)
  postprocess.*       decode, NMS, undo letterbox
  kalman.*            Kalman filter for one box (8 states)
  tracker.*           multi-object tracker (predict, match, update, IDs)
  bindings_tracker.cpp  Python interface for the Kalman filter and tracker
  capture_runner.*    capture thread and queue
  bindings.cpp        Python interface
python/
  backend.py          model.infer(x): ONNX Runtime or TensorRT
  postprocess.py      Python reference for the C++ postprocess
  kalman.py, tracker.py   Python reference for the C++ Kalman filter and tracker
  run_tracker_demo.py     full loop on a camera or video file
  track_live.py       live tracking with Ultralytics ByteTrack
optimization/
  benchmark.py        per-stage timing
  profile_model.py    times the five steps inside the model call (Nano)
  profile_buffers.py  compares ways of moving data between CPU and GPU (Nano)
  export_onnx.py      model export
server/               FastAPI app and event log
web/                  HTML, JS and CSS
tests/                parity and capture tests
tools/test_video.cpp  camera test

Results
Test setup
- Clip: 1920x1080, 25 fps, 400 frames, a dense street (cars, taxis, motorbikes, cyclists, pedestrians) with occlusions and crossings. Fixed crop to the road (x 450 to 1450, full height). Road classes only: person, bicycle, car, motorcycle, bus, truck.
- Nano: Jetson Nano 4 GB, JetPack 4.6.1, MAXN power mode, TensorRT 8.2.1, YOLOv8n FP16 engine. 100 frames measured after 10 warm-up frames.
- Mac: M1, ONNX Runtime, yolo26n.
- Run-to-run timing noise is about 3 ms, so smaller differences are not real.

Model only (TensorRT, trtexec GPU compute, mean)
Precision	  Time	  FPS	    Engine size
FP32	    69.1 ms	  14.5	  28 MB
FP16	    50.2 ms	  19.9	  13 MB
INT8	not measured yet
FP16 is about 1.4x faster than FP32 at half the file size.


Full pipeline on the Nano: what each change bought
Version	                                              Total per frame	              FPS
First working version (Python everything)	                134.0 ms	                7.5
vectorized IoU and NMS	                                  106.5 ms	                9.4
Re-measured with the final benchmark (Python capture)	    109.8 ms	                9.1
C++ capture thread (decode, crop, letterbox)	            93.7 ms	                  10.7
tensor conversion moved into C++	                        86.7 ms	                  11.5
C++ postprocess, no compiler optimization	                82.3 ms	                  12.1
Release build (-O3)	                                      75.0 ms	                  13.3
C++ Kalman filter and tracker	                            65.1 ms	                  15.4
model output downloaded into normal memory	              62.1 ms	                  16.1
Tracking output stayed identical through every step (same track IDs, same dropped tracks on the test clip).

Where the time is now (Nano, 62.1.0 ms)
Stage	                                          Time	                   Share
Capture hand-off (get() wait and copy)	        4.2 ms	                  7%
Preprocess (done on the capture thread)	        0.0 ms	                  0%
Model (TensorRT)	                              55.0 ms	                  89%
Postprocess (C++, plus a little python glue)	  2.8 ms	                  4%
Tracker (c++)	                                  0.2 ms	                  0%

The 62.1 ms is the time the main loop spends per frame, so 1000 / 62.1 gives the frame rate. Reading, cropping, letterboxing and converting the next frame takes about 22 ms more, but that runs on the capture thread while the GPU is busy, so it does not show up here. The delay from grabbing a frame to getting its result is therefore longer than 62 ms (an estimate of roughly 80 ms; not measured).

Inside the model stage (Nano)
optimization/profile_model.py times the five steps inside the model call. Before the output-copy fix:

Step	                                  Time
Copy input into the pinned buffer	      1.9 ms
Upload CPU to GPU	                      1.1 ms
Run the engine on the GPU	              51.3 ms
Download GPU to CPU	                    0.5 ms
Reshape and copy the output	            4.6 ms

Copying 2.8 MB should take well under 1 ms. It took 4.6 ms because the CPU reads pinned memory slowly on the Jetson. optimization/profile_buffers.py compared alternatives on the same frame (every variant gave identical numbers):

Variant	                                                                  Time
Output: pinned download plus copy (old)	                                  4.56 ms
Output: download straight into a normal array (now)	                      1.78 ms
Input: copy into pinned buffer plus upload (kept)	                        2.36 ms
Input: upload straight from the tensor array	                            2.52 ms (no gain)
Engine with a normal output buffer	                                      50.11 ms
Engine with managed (unified) memory output	                              55.19 ms (slower)

The model stage fell from 58.5 ms to 55.0 ms. Remaining non-GPU time is about 11 ms per frame: the capture hand-off (4.2 ms), the copies around the engine (about 4.5 ms) and postprocess (2.8 ms).

Capture thread micro-benchmark (Nano, MAXN)
Mode	                    Consumer delay	        get()wait	     FPS
Image only	              0 ms	                  22.2 ms	       43.6
Image only	              60 ms (like a model)	  0.8 ms	       16.2
With original frame	      0 ms	                  22.6 ms	       43.1
With original frame	      60 ms	                  3.4 ms	       15.6

With a model-sized delay, capture work is fully hidden behind the model. Returning the original frame (needed later for best-crop saving) costs about 2.6 ms of copying.

Mac vs Nano (first Python version, same clip)
Stage	           Mac	          Nano
decode	         3.1 ms	        12.4 ms
preprocess	     3.6 ms	        13.6 ms
model	           32.3 ms	      61.0 ms
postprocess	     2.0 ms	        22.6 ms
tracker	         1.5 ms	        24.4 ms
total	           42.6 ms	      134.0 ms

The Mac and the Nano ran different models, so the model-dependent stages are not a pure CPU-speed comparison.

How the speed-up was found
- Measure first. Per-stage timing split the 134 ms. On the Mac the model is 76% of the time. On the Nano it was only 45%: the CPU stages (about 73 ms) mattered more than the GPU.
- Profile the slow stages with cProfile. compute_IoU was called 222,482 times in 110 frames (about 2,000 times per frame), each a tiny Python calculation, about 60% of the time in NMS and the tracker.
- Vectorize. One NumPy call computes all IoUs at once. Tracker 24.4 to 8.7 ms, postprocess 22.6 to 13.1 ms.
- Move the pipeline to C++. A capture thread does decode, crop, letterbox and tensor conversion while the GPU is busy with the previous frame. Postprocess in C++ went from about 13 ms (Python) to 9.1 ms, then to 2.6 ms once the build was optimized.
- A change that backfired. Returning the model output without copying it out of the page-locked transfer buffer saved 4 ms in the model stage but made postprocess 24 ms slower, with no code change in postprocess. Likely explanation: the CPU reads that memory slowly on the Jetson. Restoring the copy fixed it.
- Port the tracker. The Kalman filter and tracker in C++ produce the same IDs and drops as the Python ones (see the parity tests). Tracker stage 8.9 ms to 0.1 ms. Python was slow here because every track made several tiny NumPy matrix calls per frame, and each call has a fixed cost.
- Profile inside the model call. The engine takes 51 ms of the 59 ms; the biggest remaining piece was the 4.6 ms output copy, the same slow-pinned-read effect as in step 5. Downloading into normal memory instead cut it to 1.8 ms. Managed memory and a direct input upload were tried and rejected because the numbers did not support them.

Tracking quality

Measured on the Mac clip with yolo26n, confidence 0.30, NMS IoU 0.50.

Detection settings
Confidence / NMS IoU	      Detections per check	    IDs created	    Time per frame
0.55 / 0.25	                5 to 11	                  40	            35.3 ms
0.40 / 0.50	                9 to 16	                  55	            35.4 ms
0.30 / 0.50	                12 to 22	                63	            35.2 ms

- Fewer IDs does not mean better tracking. At 0.55 far cars and motorbikes are never detected, so they never get an ID.
- NMS at 0.25 deletes real cars in dense traffic (the car behind overlaps the car in front). 0.5 only removes true duplicates.

Crop and tracker changes
Version	                      IDs	          Tracks with under 10 hits	      Box size in model input (smallest / 5% / median)
No crop, tracker v1	          63	          6	                              15 / 28 / 50 px
Crop to the road, tracker v1	69	          15	                            20 / 41 / 69 px
Crop, tracker v2 (cross-class 67	          13	                            20 / 41 / 69 px
match,2 tentative misses, class vote)	

In original 1080p pixels the median box went from 150 px (no crop) to 116 px (crop): objects 20 to 25 percent smaller are now tracked.

Verified against Ultralytics

On a real photo, this pipeline and Ultralytics found the same class with nearly the same box (scores 0.89 and 0.906). The small gap is expected: Ultralytics uses a "rect" letterbox with less padding, while a static TensorRT engine needs the fixed square input.

Correctness: parity tests

Every C++ stage is checked against its Python reference. The tests run on both the Mac and the Nano.

Test	                               What it checks	                                            Result
tests/test_                          C++ crop and letterbox vs Python on frame 0	              max pixel difference 0
capture_crop.py

tests/test_                         C++ tensor vs cvtColor, /255, transpose in NumPy            identical
preprocess_cpu.py

tests/test_postprocess_             400 random fake model outputs, an empty output,             same classes and scores, box 
parity.py                           and 30 real frames                                          difference 0 px

tests/test_kalman_                  600 random sequences (47,400 steps) of seen and             worst difference 9e-14
parity.py                           missed frames, state and uncertainty compared

tests/test_tracker_                 the two tracker unit scenarios, 300 random                  same IDs, classes, live-
parity.py                           sequences (36,000 frames, 1,741 drop events,                track counts and drops;
                                    crowds, label flips, duplicate boxes), and the real clip    boxes within 5e-13 px


The tensor conversion divides by 255.0 (instead of multiplying by its reciprocal) so the result is bit-identical to NumPy. The Kalman and tracker tests allow tiny rounding differences (the two use different matrix routines) but demand identical decisions. A deliberately broken tie-break made the tracker test fail immediately, so the test does catch ordering bugs.

Build and run
Mac
bash
conda activate defect
export SDKROOT=$(xcrun --show-sdk-path)       # avoids a stale SDK path in the CMake cache
cmake -S . -B build -DOpenCV_DIR=$CONDA_PREFIX/lib/cmake/opencv4
cmake --build build -j

If the build fails with odd compiler errors, rm -rf build and configure again.

bash
python python/test_tracker.py                      # tracker tests, should print PASS
python python/run_tracker_demo.py data/test.mp4    # saves runs/tracked.mp4
python optimization/benchmark.py data/test.mp4     # per-stage timing
python server/app.py                               # web version at http://localhost:8000

Benchmark switches (environment variables):

Variable	Values	Meaning
BACKEND	onnx, trt	model runner
CAPTURE	py, cpp, cpp_tensor	Python OpenCV, C++ capture thread, or C++ thread plus tensor
POST	py, cpp	Python or C++ postprocess
TRACKER	py, cpp	Python or C++ tracker
SHOW	0, 1	window on or off (use 0 over SSH)
Jetson Nano (JetPack 4.6.1, Python 3.6)

The system CMake (3.10) is too old, so install a newer one for your user:

bash
pip3 install --user cmake pybind11
export PATH=$HOME/.local/bin:$PATH

Build the engine on the Nano itself (an engine only works on the GPU and TensorRT version it was built for):

bash
/usr/src/tensorrt/bin/trtexec --onnx=yolov8n.onnx --fp16 --workspace=512 \
  --saveEngine=models/yolov8n_fp16.engine

Build and run (-j2 because of 4 GB RAM):

bash
cmake -S . -B build -Dpybind11_DIR=$(python3 -m pybind11 --cmakedir)
cmake --build build -j2
SHOW=0 BACKEND=trt CAPTURE=cpp_tensor POST=cpp TRACKER=cpp python3 optimization/benchmark.py data/test.mp4

Use full-speed power mode for measurements (sudo nvpmodel -m 0, sudo jetson_clocks) with a 5V 4A barrel-jack supply.

Tests
bash
python3 tests/test_capture_crop.py
python3 tests/test_preprocess_cpu.py
python3 tests/test_kalman_parity.py
BACKEND=trt python3 tests/test_postprocess_parity.py   # use BACKEND=onnx on the Mac
BACKEND=trt python3 tests/test_tracker_parity.py       # part C runs the real clip
Show the video on the Nano's monitor

run_tracker_demo.py opens a window (it still uses the Python path, so it runs slower than the benchmark). Over SSH the window must be sent to the desktop that is logged in on the Nano. Check which display that is:

bash
ps aux | grep -i "[X]org"

There can be two servers: the login screen (:0) and your session (:1, key under /run/user/<your uid>/). Then:

bash
DISPLAY=:1 XAUTHORITY=/run/user/1000/gdm/Xauthority BACKEND=trt python3 python/run_tracker_demo.py data/test.mp4

Stop programs with Ctrl+C. Ctrl+Z only pauses them and they keep holding the GPU.

Lessons learned
Build type matters. With no CMAKE_BUILD_TYPE, CMake compiles your own C++ with no optimization at all. CMakeLists.txt now defaults to Release (-O3). The same postprocess code went from 9.1 ms to 2.6 ms. To check what a build really uses, read build/CMakeFiles/<target>.dir/flags.make, not the cache file.
Importing NumPy lazily from a C++ thread can hang. When the capture thread was running and the first NumPy import happened inside get(), the process hung on the Nano. The module now imports NumPy when it loads.
On the Jetson the CPU reads pinned memory slowly. Reading the model output out of a page-locked buffer took 4.6 ms for 2.8 MB. Downloading straight into a normal array took 1.8 ms. Both times this showed up as a mysteriously slow stage.
Profile inside a stage before optimizing it. The model stage looked like one 60 ms block. Splitting it showed the engine is 51 ms and the one fixable piece was a single copy.
Not every optimization helps. Managed memory made the engine 5 ms slower, and uploading directly from the tensor array saved nothing. Both were rejected.
Keep a reference implementation. Every C++ stage has its Python original next to it and a test that compares them. That is what makes a 3x faster rewrite trustworthy.
Object size in the model input is the real limit, not distance. Tracking gets patchy below about 28 px in the 640x640 input. A 1920-wide frame is shrunk by 0.333, so a car needs to be about 84 px tall in the original.
Letterbox scale is set by the longer side. Cropping the longer side gives the model more pixels per object at no extra model time. This matters for a fixed camera over a parcel belt.
Hidden-until-confirmed IDs filter ghosts but hurt far objects, which flicker and rarely reach three hits in a row.
The Kalman boxes stay close to the raw detections. Its value here is keeping IDs through short misses and occlusions, not smoothing.
Matching only within the same class resets IDs when the label flips between car, truck and bus. Matching across vehicle classes fixed that.
Measure every change. One "obvious" optimization made the next stage 24 ms slower.
Known limitations
NMS removes duplicate boxes, not parts of one object. A very large close-up object can produce several boxes.
COCO has no class for everything (a yellow marker is detected as a toothbrush). Specific items such as parcels need a custom-trained model.
Motorbike riders are often labelled person.
Far, small objects flicker (see the size limit above).
The crop is fixed and assumes a fixed camera. Anything outside it is invisible.
Greedy matching is not optimal; Hungarian matching would fix rare swaps.
The model call is still Python. About 11 ms per frame is non-GPU time that could still be trimmed (hand-off copy, copies around the engine, postprocess glue).
The camera path on the Nano (V4L2) is built but not tested yet.
Roadmap
[x] Live capture and letterbox in C++ (pybind11)
[x] TensorRT FP16 on the Jetson Nano
[x] Hand-written decode, NMS, Kalman filter and tracker (Python)
[x] C++ capture thread, tensor conversion and postprocess, with parity tests
[x] FastAPI server with live stream, stats and model switching
[x] Kalman filter and tracker in C++, with parity tests
[x] Profile the model stage and fix the slow output copy
[ ] Best crop per track in C++ (next)
[ ] Server worker for the Nano (Python 3.6, TensorRT, C++ tracker) with the existing web page
[ ] Zero-copy frame hand-off and a two-thread pipeline (low priority: about 3 to 4 ms each)
[ ] Event log: saved best crops by class (SQLite and gallery)
[ ] INT8 timing test, and calibration if it is worth it
[ ] CUDA preprocessing kernel (only if it still pays off after the above)
[ ] Fine-tuned parcel model through the same pipeline