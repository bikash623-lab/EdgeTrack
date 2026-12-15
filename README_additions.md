## Roadmap

- [x] Live capture and letterbox preprocessing (C++ / pybind11)
- [x] YOLO detection and ByteTrack tracking
- [x] FastAPI server with live stream, stats and model switching
- [ ] Jetson Nano deployment with TensorRT (FP16)
- [ ] Kalman-filter tracker, CUDA preprocessing kernel
- [ ] Event logging: save the best crop per track ID, by class (SQLite + gallery)
- [ ] Per-class handlers: license plate reading for cars, enrolled-face
      matching for people (consent-based, on-device only)
- [ ] Quantization and pruning benchmarks

## Commands

All Mac commands assume you are in the project root with the environment active:

```bash
conda activate defect
cd ~/Desktop/Defect-vision
```

### Build the C++ part (Mac)

```bash
cmake -S . -B build -DOpenCV_DIR=$CONDA_PREFIX/lib/cmake/opencv4
cmake --build build -j
```

For a clean rebuild after odd errors, run `rm -rf build` first.

### Run (Mac)

```bash
./build/test_video 0                   # camera test, Esc to quit
python python/track_live.py            # live tracking window
python server/app.py                   # web version at http://localhost:8000
```

Server settings come from environment variables:

```bash
MODEL=parcel python server/app.py              # start with the parcel model
SOURCE=data/test.mp4 python server/app.py      # video file instead of camera
CONF=0.4 PORT=8001 python server/app.py        # other threshold or port
```

### Models and packages (Mac)

```bash
python optimization/export_onnx.py                     # export .pt to .onnx
pip install fastapi uvicorn websockets aiofiles        # web server packages
curl -s http://localhost:8000/stats                    # check the API
```

### Stop things and free the camera (Mac)

```bash
# Ctrl+C stops a program (never Ctrl+Z)
pkill -f "server/app.py"
pkill -f track_live.py
jobs                      # list suspended jobs, then: kill %1
ps aux | grep -i python | grep -v grep
conda deactivate
```

### Git

```bash
git status
git add .
git commit -m "Add FastAPI server and web UI"
git push
```

First push only, after creating an empty repo on GitHub:

```bash
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```

On the Nano: `git clone <url>` once, then `git pull` after each push from the Mac.

### Jetson Nano: connect and copy files

```bash
ssh bmalla7@10.0.0.125
scp yolov8n.onnx bmalla7@10.0.0.125:~/       # run on the Mac
sudo shutdown now                            # clean shutdown, run on the Nano
```

### Jetson Nano: power mode, monitoring, swap

```bash
sudo nvpmodel -q          # current mode (0 = MAXN, 1 = 5W)
sudo nvpmodel -m 1        # 5W, safe on micro-USB power
sudo nvpmodel -m 0        # MAXN, only with the 5V 4A barrel-jack supply
sudo jetson_clocks        # lock clocks at maximum (MAXN testing only)
tegrastats                # live RAM, GPU, temperature, power
sudo swapon /swapfile     # turn swap on after a reboot
free -h                   # check memory
```

### Jetson Nano: build a TensorRT engine

Use the barrel-jack power supply (with the J48 jumper) for this.

```bash
nohup /usr/src/tensorrt/bin/trtexec --onnx=yolov8n.onnx --fp16 --workspace=512 \
  --saveEngine=yolov8n_fp16.engine > yolov8n_build.log 2>&1 &
tail -f yolov8n_build.log
grep -E "PASSED|FAILED|GPU Compute|\[E\]" yolov8n_build.log | tail
```
# Kill camera
ps aux | grep -i -E "python|test_video" | grep -v grep

kill -9 79769