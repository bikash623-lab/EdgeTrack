"""Defect_vision live server: MJPEG stream + stats + WebSocket + settings, all models at once"""

import asyncio
import json
import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from typing import Annotated, Literal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "build"))

# Lets the Mac GPU hand unsupported steps to the CPU. Must be set before torch loads.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


import cv2
import vision_core
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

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
if os.environ.get("MODEL") in MODELS:  # optional: run only this one
    MODELS = {os.environ["MODEL"]: MODELS[os.environ["MODEL"]]}

SOURCE = os.environ.get("SOURCE", "0")
CONF = float(os.environ.get("CONF", "0.25"))
SAME_OBJECT_OVERLAP = 0.6  # two models' boxes overlapping this much = one object
SETTINGS_FILE = os.path.join(ROOT, "settings.json")

# Starting settings. The Settings page changes them and saves them to SETTINGS_FILE.
# The parcel model gets a higher limit: it sometimes calls other things a parcel.
DEFAULT_SETTINGS = {
    "use": "all",  # "all" or one model name
    "conf": {"coco": CONF, "parcel": float(os.environ.get("PARCEL_CONF", "0.6"))},
    "iou": 0.7,    # how much one model's boxes may overlap before they are merged
    "ignore": [],  # class names to skip
}
HOST = os.environ.get("HOST", "127.0.0.1")  # set HOST=0.0.0.0 to expose on the LAN
PORT = int(os.environ.get("PORT", "8000"))
MAX_TRACKED_IDS = 10000  # cap on remembered track IDs

WEB_DIR = os.path.join(ROOT, "web")
INDEX_HTML = os.path.join(WEB_DIR, "index.html")
FALLBACK_HTML = """<!DOCTYPE html>
<html><head><title>Live Object Tracking</title></head>
<body><h1>Live Object Tracking</h1><img src="/stream" alt="Live stream"></body></html>"""


Fraction = Annotated[float, Field(ge=0.05, le=0.95)]


class Settings(BaseModel):
    """What the Settings page may send. Anything else is refused."""
    use: Literal["all", "coco", "parcel"] = "all"
    conf: dict[Literal["coco", "parcel"], Fraction] = {}
    iou: Fraction = 0.7
    ignore: list[Annotated[str, Field(max_length=60)]] = Field(default=[], max_length=200)


def load_settings():
    """Saved settings if there are any, otherwise the defaults"""
    settings = {**DEFAULT_SETTINGS, "conf": dict(DEFAULT_SETTINGS["conf"])}
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            saved = Settings.model_validate_json(f.read()).model_dump()
    except FileNotFoundError:
        return settings
    except Exception:
        log.warning("ignoring unreadable %s", SETTINGS_FILE)
        return settings
    settings.update(saved, conf={**settings["conf"], **saved["conf"]})
    return settings


def save_settings(settings):
    """Write to a temporary file first, so a crash can't leave half a file"""
    tmp = SETTINGS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    os.replace(tmp, SETTINGS_FILE)


class Shared:
    """Latest frame + stats, written by the worker, read by the web handlers"""

    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg = None
        self.frame_no = 0
        self.running = True
        self.started = time.time()
        self.settings = load_settings()  # replaced as a whole, never changed in place
        self.class_names = {}  # model name -> its class names, once the models load
        self.reset_requested = False  # set by POST /reset, handled by the worker
        self.resets = 0  # how many resets so far, so every open page can notice one
        self.viewers = 0  # open /stream connections; no viewers = skip drawing + JPEG
        self.stats = {"status": "starting", "models": list(MODELS),
                      "fps": 0.0, "infer_ms": 0.0, "frame_id": 0,
                      "tracked_now": 0, "total_unique": 0,
                      "detections": [], "counts": {}}


shared = Shared()


class ObjectIds:
    """One numbering for all models, since each model's tracker counts from 1"""

    def __init__(self):
        self.ids = {}
        self.total = 0

    def get(self, model_name, track_id):
        if track_id is None:
            return None  # not tracked yet
        key = (model_name, track_id)
        number = self.ids.pop(key, None)
        if number is None:
            self.total += 1
            number = self.total
        self.ids[key] = number  # put back last, so the first key is the oldest
        if len(self.ids) > MAX_TRACKED_IDS:
            del self.ids[next(iter(self.ids))]
        return number


def pick_device():
    """Fastest available: NVIDIA GPU, Mac GPU, or CPU"""
    import torch

    if os.environ.get("DEVICE"):
        return os.environ["DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def overlap(a, b):
    """How much two boxes cover each other: 0 = not at all, 1 = the same box"""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    both = w * h
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def runs(settings, models, model_name):
    """Is this model switched on? A missing chosen model means: run them all."""
    return settings["use"] not in models or settings["use"] == model_name


def detect(models, image, device, settings):
    """Run the chosen models on the image and return one combined list"""
    found = []
    for model_name, model in models.items():
        if not runs(settings, models, model_name):
            continue
        wanted = [i for i, name in model.names.items() if name not in settings["ignore"]]
        if not wanted:
            continue  # every class of this model is ignored
        res = model.track(image, persist=True, tracker="bytetrack.yaml",
                          conf=settings["conf"][model_name], iou=settings["iou"],
                          classes=wanted, device=device, verbose=False)[0]
        boxes = res.boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        for tid, c, s, box in zip(ids, boxes.cls.tolist(), boxes.conf.tolist(),
                                  boxes.xyxy.tolist()):
            found.append({"model": model_name, "track_id": tid, "cls_no": int(c),
                          "cls": res.names[int(c)], "conf": round(float(s), 2), "box": box})

    # Both models can find the same object: keep the more confident answer
    kept = []
    for d in sorted(found, key=lambda d: d["conf"], reverse=True):
        if not any(k["model"] != d["model"]
                   and overlap(k["box"], d["box"]) > SAME_OBJECT_OVERLAP for k in kept):
            kept.append(d)
    return kept


def draw(image, objects):
    """Draw a labeled box around each object. Colors are blue, green, red."""
    from ultralytics.utils.plotting import Annotator, colors

    picture = Annotator(image.copy())
    for d in objects:
        if d["cls"].startswith("defective"):
            color = (69, 69, 214)  # red
        elif d["model"] == "parcel":
            color = (58, 163, 242)  # orange
        else:
            color = colors(d["cls_no"], bgr=True)
        number = "" if d["id"] is None else f"{d['id']} "
        picture.box_label(d["box"], f"{number}{d['cls'].replace('_', ' ')} {d['conf']:.0%}", color)
    return picture.result()


def worker():
    """Capture -> track -> annotate -> publish. Runs in a background thread."""
    cap = None
    try:
        from ultralytics import YOLO

        device = pick_device()
        models = {name: YOLO(path) for name, path in MODELS.items()}
        shared.class_names = {name: list(m.names.values()) for name, m in models.items()}
        log.info("running models %s on %s", list(models), device)
        src = int(SOURCE) if SOURCE.isdigit() else SOURCE
        cap = vision_core.Capture(src, 640)
        cap.start()

        object_ids = ObjectIds()
        frames, t_fps, fps = 0, time.time(), 0.0

        while shared.running:
            item = cap.get(1000)
            if item is None:
                if cap.finished():
                    break
                continue

            if shared.reset_requested:  # start counting objects from 1 again
                shared.reset_requested = False
                shared.resets += 1
                object_ids = ObjectIds()

            settings = shared.settings
            t0 = time.time()
            objects = detect(models, item["image"], device, settings)
            infer_ms = (time.time() - t0) * 1000.0

            counts = {}
            for d in objects:
                d["id"] = object_ids.get(d["model"], d["track_id"])
                counts[d["cls"]] = counts.get(d["cls"], 0) + 1
            # Steady order, so rows don't jump around. Objects without an ID go last.
            objects.sort(key=lambda d: (d["id"] is None, d["id"] or 0))

            jpeg = None
            if shared.viewers > 0:  # only draw + encode when someone is watching
                ok, buf = cv2.imencode(".jpg", draw(item["image"], objects),
                                       [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    continue
                jpeg = buf.tobytes()

            frames += 1
            if time.time() - t_fps >= 1.0:
                fps = frames / (time.time() - t_fps)
                frames, t_fps = 0, time.time()

            in_use = [m for m in models if runs(settings, models, m)]
            stats = {"status": "running", "models": in_use, "fps": round(fps, 1),
                     "infer_ms": round(infer_ms, 1), "frame_id": item["id"],
                     "tracked_now": len(objects), "total_unique": object_ids.total,
                     "detections": [{"id": d["id"], "cls": d["cls"], "conf": d["conf"]}
                                    for d in objects],
                     "counts": counts, "resets": shared.resets}

            with shared.cond:
                shared.stats = stats  # whole-dict swap, so readers never see half
                if jpeg is not None:
                    shared.jpeg = jpeg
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
    with shared.cond:
        shared.viewers += 1
        last = shared.frame_no  # wait for a fresh picture, not one left from before
    try:
        while shared.running:
            with shared.cond:
                shared.cond.wait_for(lambda: shared.frame_no != last or not shared.running,
                                     timeout=2.0)
                if shared.frame_no == last:
                    continue
                last, jpeg = shared.frame_no, shared.jpeg
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
    finally:
        with shared.cond:
            shared.viewers -= 1  # runs when the browser tab closes


@app.get("/stream")
def stream():
    return StreamingResponse(
        mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/stats")
def stats():
    return JSONResponse(shared.stats)


@app.get("/settings")
def get_settings():
    return {"settings": shared.settings, "classes": shared.class_names}


@app.post("/settings")
def change_settings(new: Settings):
    settings = new.model_dump()
    settings["conf"] = {**shared.settings["conf"], **settings["conf"]}
    try:
        save_settings(settings)
    except OSError:
        log.exception("could not save settings")
        return JSONResponse({"error": "could not save settings"}, status_code=500)
    shared.settings = settings
    return {"settings": settings}


@app.post("/reset")
def reset_count():
    shared.reset_requested = True
    return {"reset": True}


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
    uvicorn.run(app, host=HOST, port=PORT, timeout_graceful_shutdown=2)
