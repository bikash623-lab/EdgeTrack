"""Defect_vision live server: MJPEG stream + stats + WebSocket + model switch"""

import asyncio
import json
import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "build"))


import cv2
import vision_core
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

log = logging.getLogger("defect_vision")
logging.basicConfig(level=logging.INFO)


# Settings (override with environment variables)
ALL_MODELS = {
    "coco": os.environ.get("COCO_MODEL", os.path.join(ROOT, "models", "yolo26n.pt")),
    "parcel": os.environ.get("PARCEL_MODEL", os.path.join(ROOT, "models", "parcel_best.pt")),
}


# Keep only the models whose file actually exists
MODELS = {k: v for k, v in ALL_MODELS.items() if os.path.exists(v)}
if not MODELS:
    sys.exit("No model files found. Expected: " + ", ".join(ALL_MODELS.values()))
DEFAULT_MODEL = os.environ.get("MODEL", "coco")
if DEFAULT_MODEL not in MODELS:
    DEFAULT_MODEL = sorted(MODELS.keys())[0]

SOURCE = os.environ.get("SOURCE", "0")
CONF = float(os.environ.get("CONF", "0.25"))
HOST = os.environ.get("HOST", "127.0.0.1")  # set HOST=0.0.0.0 to expose on the LAN
PORT = int(os.environ.get("PORT", "8000"))
MAX_TRACKED_IDS = 10000  # cap on remembered track IDs for total_unique

WEB_DIR = os.path.join(ROOT, "web")
INDEX_HTML = os.path.join(WEB_DIR, "index.html")
FALLBACK_HTML = """<!DOCTYPE html>
<html><head><title>Live Object Tracking</title></head>
<body><h1>Live Object Tracking</h1><img src="/stream" alt="Live stream"></body></html>"""


class Shared:
    """Latest frame + stats, written by the worker, read by the web handlers"""

    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg = None
        self.frame_no = 0
        self.running = True
        self.started = time.time()
        self.requested = DEFAULT_MODEL
        self.stats = {"status": "starting", "model": DEFAULT_MODEL,
                      "fps": 0.0, "infer_ms": 0.0, "frame_id": 0,
                      "tracked_now": 0, "total_unique": 0,
                      "detections": [], "counts": {}}


shared = Shared()


def worker():
    """Capture -> track -> annotate -> publish. Runs in a background thread."""
    cap = None
    try:
        from ultralytics import YOLO

        active = shared.requested
        model = YOLO(MODELS[active])
        src = int(SOURCE) if SOURCE.isdigit() else SOURCE
        cap = vision_core.Capture(src, 640)
        cap.start()

        seen = {}  # track id -> class name (unique count)
        frames, t_fps, fps = 0, time.time(), 0.0

        while shared.running:
            if shared.requested != active:  # the user picked another model
                active = shared.requested
                model = YOLO(MODELS[active])
                seen.clear()  # new model = new track IDs

            item = cap.get(1000)
            if item is None:
                if cap.finished():
                    break
                continue

            t0 = time.time()
            res = model.track(item["image"], persist=True, tracker="bytetrack.yaml",
                              conf=CONF, verbose=False)[0]
            infer_ms = (time.time() - t0) * 1000.0

            dets, counts = [], {}
            boxes = res.boxes
            ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
            for tid, c, s in zip(ids, boxes.cls.tolist(), boxes.conf.tolist()):
                name = res.names[int(c)]
                dets.append({"id": tid, "cls": name, "conf": round(float(s), 2)})
                counts[name] = counts.get(name, 0) + 1
                if tid is not None and (tid in seen or len(seen) < MAX_TRACKED_IDS):
                    seen[tid] = name

            ok, buf = cv2.imencode(".jpg", res.plot(), [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                continue

            frames += 1
            if time.time() - t_fps >= 1.0:
                fps = frames / (time.time() - t_fps)
                frames, t_fps = 0, time.time()

            stats = {"status": "running", "model": active, "fps": round(fps, 1),
                     "infer_ms": round(infer_ms, 1), "frame_id": item["id"],
                     "tracked_now": len(dets), "total_unique": len(seen),
                     "detections": dets, "counts": counts}

            with shared.cond:
                shared.jpeg = buf.tobytes()
                shared.stats = stats  # whole-dict swap, so readers never see half
                shared.frame_no += 1
                shared.cond.notify_all()
        shared.stats = dict(shared.stats, status="stopped")
    except Exception:
        log.exception("worker crashed")
        shared.stats = dict(shared.stats, status="error")
    finally:
        if cap is not None:
            cap.stop()


@asynccontextmanager
async def lifespan(_app):
    t = threading.Thread(target=worker, daemon=True)
    t.start()
    yield
    shared.running = False
    with shared.cond:
        shared.cond.notify_all()


app = FastAPI(title="EdgeTrack", lifespan=lifespan)
if os.path.isdir(WEB_DIR):
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    if not os.path.exists(INDEX_HTML):
        return FALLBACK_HTML
    with open(INDEX_HTML, encoding="utf-8") as f:
        return f.read()


def mjpeg():
    last = -1
    while shared.running:
        with shared.cond:
            shared.cond.wait_for(lambda: shared.frame_no != last or not shared.running,
                                 timeout=2.0)
            if shared.frame_no == last or shared.jpeg is None:
                continue
            last, jpeg = shared.frame_no, shared.jpeg
        yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
               + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")


@app.get("/stream")
def stream():
    return StreamingResponse(
        mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/stats")
def stats():
    return JSONResponse(shared.stats)


@app.get("/models")
def list_models():
    return {"available": sorted(MODELS.keys()), "active": shared.stats["model"]}


@app.post("/model/{name}")
def choose_model(name: str):
    if name not in MODELS:
        return JSONResponse({"error": "unknown model"}, status_code=404)
    shared.requested = name
    return {"requested": name}


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            await websocket.send_text(json.dumps(shared.stats))
            await asyncio.sleep(0.2)
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("websocket error")


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
