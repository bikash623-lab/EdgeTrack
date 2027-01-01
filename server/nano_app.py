
"""EdgeTrack on the Jetson Nano: the whole pipeline plus the web page.

    HOST=0.0.0.0 BACKEND=trt python3 server/nano_app.py [video file or camera number]

Then open  http://<the Nano's address>:8000  in a browser on any computer on the same network.

Who does what:
    main thread     capture (C++) -> model call (Python) -> postprocess (C++) -> tracker (C++) -> best crops (C++)
                    The TensorRT/CUDA context belongs to this thread, so the model must only be called here.
    encoder thread  draws the boxes and makes the JPEG for the page (C++, runs only while someone watches)
    web thread      FastAPI/uvicorn: the page, /stream (video), /ws (numbers), /settings, /crops

Runs on Python 3.6 (JetPack 4.6) with: fastapi==0.83.0 starlette==0.19.1 uvicorn==0.15.0
pydantic==1.9.2 websockets==9.1 typing_extensions==4.1.1 aiofiles==0.8.0.
There is no login: only use it on a network you trust.

Settings (environment variables):
    BACKEND onnx|trt (default onnx)   MODEL path          SOURCE video file or camera number (or the first argument)
    HOST (default 127.0.0.1)          PORT (default 8000) CROP "x1,y1,x2,y2" or "none"
    OUT folder for the best crops (default out/live)      SHARP_K sharpness weight (0 = off)
    STREAM_WIDTH (640)  JPEG_QUALITY (80)  LOOP 1 = start a video file again when it ends (default for files)
    STREAM_FPS  most pictures per second sent to the page (default 10, 0 = every frame). Tracking always
                runs on every frame; only the picture for the page is skipped. Drawing and sending pictures
                takes CPU and memory bandwidth from the model on the Nano, so fewer pictures = faster tracking.
"""
import asyncio
import json
import logging
import os
import sys
import threading
import time
from typing import Dict, List
from urllib.parse import quote

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "build"))

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, confloat, constr

import vision_core
from backend import load_model
from coco_names import COCO_NAMES

log = logging.getLogger("edgetrack")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


# ---------------------------------------------------------------- configuration
BACKEND = os.environ.get("BACKEND", "onnx")
MODEL = os.environ.get("MODEL", os.path.join(
    ROOT, "models", "yolo26n.onnx" if BACKEND == "onnx" else "yolov8n_fp16.engine"))
SOURCE = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SOURCE", os.path.join(ROOT, "data", "test.mp4"))
LOOP = os.environ.get("LOOP", "0" if SOURCE.isdigit() else "1") == "1"
OUT = os.path.abspath(os.environ.get("OUT", os.path.join(ROOT, "out", "live")))
crop_text = os.environ.get("CROP", "450,0,1450,1080")
CROP = [] if crop_text.lower() == "none" else [int(v) for v in crop_text.split(",")]
SHARP_K = float(os.environ.get("SHARP_K", "50"))
STREAM_WIDTH = int(os.environ.get("STREAM_WIDTH", "640"))
JPEG_QUALITY = int(os.environ.get("JPEG_QUALITY", "80"))
STREAM_FPS = float(os.environ.get("STREAM_FPS", "10"))
HOST = os.environ.get("HOST", "127.0.0.1")       # set HOST=0.0.0.0 to reach it from other computers
PORT = int(os.environ.get("PORT", "8000"))

ALL_CLASSES = list(range(len(COCO_NAMES)))        # the model knows all 80 COCO classes
TRAFFIC = [0, 1, 2, 3, 5, 7]                      # person, bicycle, car, motorcycle, bus, truck: on by default
SETTINGS_FILE = os.path.join(ROOT, "nano_settings.json")
WEB_DIR = os.path.join(ROOT, "web")
INDEX_HTML = os.path.join(WEB_DIR, "index.html")
GALLERY_MAX = 500                                 # crops the page keeps (the files on disk are never deleted)

DEFAULT_SETTINGS = {
    "use": "all",                  # kept so the same page works with the Mac server
    "conf": {"coco": 0.3},         # detections below this confidence are dropped
    "iou": 0.5,                    # boxes overlapping more than this are merged (NMS)
    "ignore": [n for i, n in enumerate(COCO_NAMES) if i not in TRAFFIC],   # class names to skip: all but TRAFFIC
}


# ---------------------------------------------------------------- settings
Fraction = confloat(ge=0.05, le=0.95)


class Settings(BaseModel):
    """What the Settings page may send. Anything else is refused."""
    use: str = "all"
    conf: Dict[str, Fraction] = {}
    iou: Fraction = 0.5
    ignore: List[constr(max_length=60)] = []


def parse_settings(text):
    """Works with pydantic 1 (the Nano) and pydantic 2 (a newer Mac)."""
    if hasattr(Settings, "model_validate_json"):
        return Settings.model_validate_json(text)
    return Settings.parse_raw(text)


def settings_to_dict(settings):
    return settings.model_dump() if hasattr(settings, "model_dump") else settings.dict()


def load_settings():
    settings = dict(DEFAULT_SETTINGS, conf=dict(DEFAULT_SETTINGS["conf"]))
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            saved = settings_to_dict(parse_settings(f.read()))
    except FileNotFoundError:
        return settings
    except Exception:
        log.warning("ignoring unreadable %s", SETTINGS_FILE)
        return settings
    settings.update(saved, conf=dict(settings["conf"], **saved["conf"]))
    return settings


def save_settings(settings):
    tmp = SETTINGS_FILE + ".tmp"                  # write to a temporary file first: a crash can't leave half a file
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    os.replace(tmp, SETTINGS_FILE)


# ---------------------------------------------------------------- shared state
class Shared(object):
    """What the threads hand to each other. The pipeline writes, the web handlers read."""

    def __init__(self):
        self.running = True
        self.settings = load_settings()           # replaced as a whole, never changed in place
        self.class_names = {}
        self.stats = {"status": "starting", "models": ["coco"], "fps": 0.0, "infer_ms": 0.0,
                      "frame_id": 0, "tracked_now": 0, "total_unique": 0, "detections": [],
                      "counts": {}, "resets": 0, "crops_saved": 0}
        self.reset_requested = False
        self.resets = 0
        self.viewers = 0                          # open /stream connections: nobody watching = no drawing, no JPEG
        # frame + tracks waiting to be drawn (only the newest matters)
        self.job_cond = threading.Condition()
        self.job = None
        self.job_no = 0
        # the newest finished picture
        self.cond = threading.Condition()
        self.jpeg = None
        self.frame_no = 0
        # best crops that were saved, newest first
        self.gallery = []
        self.crops_saved = 0
        self.last_infer_ms = 0.0


shared = Shared()


class RateLimiter(object):
    """Lets at most `per_second` events through each second, spread evenly (0 = no limit)."""

    def __init__(self, per_second):
        self.interval = 1.0 / per_second if per_second > 0 else 0.0
        self.due = 0.0

    def ready(self, now):
        if now < self.due:
            return False
        # the next one is due one interval later; if we fell behind, do not try to catch up with a burst
        self.due = max(self.due + self.interval, now - self.interval)
        return True


def encoder_loop():
    """Draw the boxes and make the JPEG for the page. C++ does the work and lets go of the
    Python lock while it runs, so this does not slow the main loop."""
    last = 0
    region = CROP if CROP else [0, 0, 0, 0]
    while shared.running:
        with shared.job_cond:
            shared.job_cond.wait_for(lambda: shared.job_no != last or not shared.running, timeout=1.0)
            if shared.job_no == last:
                continue
            last = shared.job_no
            frame, tracks = shared.job
        try:
            jpeg = vision_core.annotate_jpeg(frame, tracks, COCO_NAMES, region, STREAM_WIDTH, JPEG_QUALITY)
        except Exception:
            log.exception("could not make the picture")
            continue
        with shared.cond:
            shared.jpeg = jpeg
            shared.frame_no += 1
            shared.cond.notify_all()


# ---------------------------------------------------------------- the pipeline (main thread)
def open_capture():
    src = int(SOURCE) if SOURCE.isdigit() else SOURCE
    cap = vision_core.Capture(src, 640, CROP, True)
    cap.start()
    return cap


def remember_crop(store, drop):
    """A track ended: save its best picture and add it to the list the page shows."""
    track_id = drop[0]
    info = store.info(track_id)
    path = store.finish(track_id)
    if not path or info is None:
        return
    shared.crops_saved += 1
    entry = {"id": track_id, "cls": COCO_NAMES[info["class_id"]], "seen": info["seen"],
             "sharpness": round(info["sharpness"], 1),
             "url": "/crop_files/" + quote(os.path.relpath(path, OUT)) + "?v=" + str(int(time.time() * 1000))}
    shared.gallery.insert(0, entry)
    del shared.gallery[GALLERY_MAX:]


def pipeline():
    shared.stats = dict(shared.stats, status="starting")
    log.info("loading the model: %s (%s)", MODEL, BACKEND)
    model = load_model(BACKEND, MODEL)             # creates the CUDA context in THIS thread
    shared.class_names = {"coco": list(COCO_NAMES)}     # Settings shows every class the model knows

    tracker = vision_core.Tracker(print_drops=False)
    store = vision_core.BestCropStore(OUT, CROP if CROP else [0, 0, 0, 0], COCO_NAMES, SHARP_K)
    cap = open_capture()
    log.info("running on %s", SOURCE)

    counted, window_start, infer_sum, fps = 0, time.time(), 0.0, 0.0
    picture_limit = RateLimiter(STREAM_FPS)
    last_settings, wanted = None, set(ALL_CLASSES)
    try:
        while shared.running:
            f = cap.get(1000)
            if f is None:
                if cap.finished():
                    if not LOOP:
                        break
                    cap.stop()                     # video file ended: play it again
                    cap = open_capture()
                continue

            if shared.reset_requested:             # count objects from 1 again
                shared.reset_requested = False
                store.finish_all()
                tracker = vision_core.Tracker(print_drops=False)
                shared.gallery = []
                shared.crops_saved = 0
                shared.resets += 1

            settings = shared.settings
            if settings is not last_settings:      # the Settings page changed something
                ignored = set(settings["ignore"])
                wanted = set(i for i in ALL_CLASSES if COCO_NAMES[i] not in ignored)
                last_settings = settings

            t0 = time.perf_counter()
            out = model.infer(f["tensor"])
            infer_sum += time.perf_counter() - t0

            boxes, scores, class_ids = vision_core.postprocess(
                out, f["scale"], f["pad_x"], f["pad_y"], f["view_w"], f["view_h"],
                settings["conf"].get("coco", 0.3), settings["iou"])
            keep = [j for j, c in enumerate(class_ids) if int(c) in wanted]
            boxes, scores, class_ids = boxes[keep], scores[keep], class_ids[keep]
            if len(boxes):
                boxes[:, [0, 2]] += f["crop_x"]    # back to full-frame pixels
                boxes[:, [1, 3]] += f["crop_y"]

            tracks = tracker.update(boxes, scores, class_ids)
            store.update(f["frame"], tracks)
            for drop in tracker.take_drops():
                remember_crop(store, drop)

            if shared.viewers > 0 and picture_limit.ready(time.perf_counter()):
                # hand the frame to the encoder thread
                with shared.job_cond:
                    shared.job = (f["frame"], tracks)
                    shared.job_no += 1
                    shared.job_cond.notify_all()

            counted += 1
            now = time.time()
            if now - window_start >= 1.0:
                fps = counted / (now - window_start)
                shared.last_infer_ms = 1000.0 * infer_sum / counted
                counted, window_start, infer_sum = 0, now, 0.0

            counts = {}
            detections = []
            for t in tracks:
                name = COCO_NAMES[t[5]]
                counts[name] = counts.get(name, 0) + 1
                detections.append({"id": t[0], "cls": name, "conf": round(t[6], 2)})
            detections.sort(key=lambda d: d["id"])
            shared.stats = {"status": "running", "models": ["coco"], "fps": round(fps, 1),
                            "infer_ms": round(shared.last_infer_ms, 1),
                            "frame_id": f["id"], "tracked_now": len(tracks),
                            "total_unique": tracker.next_id - 1, "detections": detections,
                            "counts": counts, "resets": shared.resets,
                            "crops_saved": shared.crops_saved}
        shared.stats = dict(shared.stats, status="stopped")
    finally:
        cap.stop()
        store.finish_all()                         # tracks still alive: save their best pictures too


# ---------------------------------------------------------------- the web side
os.makedirs(OUT, exist_ok=True)
app = FastAPI(title="EdgeTrack")
if os.path.isdir(WEB_DIR):
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
app.mount("/crop_files", StaticFiles(directory=OUT), name="crop_files")


@app.get("/", response_class=HTMLResponse)
def index():
    if not os.path.exists(INDEX_HTML):
        return "<h1>EdgeTrack</h1><img src='/stream'>"
    with open(INDEX_HTML, encoding="utf-8") as f:
        return f.read()


def mjpeg():
    with shared.cond:
        shared.viewers += 1
        last = shared.frame_no                    # wait for a fresh picture, not one left from before
    try:
        while shared.running:
            with shared.cond:
                shared.cond.wait_for(lambda: shared.frame_no != last or not shared.running, timeout=2.0)
                if shared.frame_no == last:
                    continue
                last, jpeg = shared.frame_no, shared.jpeg
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
    finally:
        with shared.cond:
            shared.viewers -= 1                   # runs when the browser tab closes


@app.get("/stream")
def stream():
    return StreamingResponse(mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/stats")
def stats():
    return JSONResponse(shared.stats)


@app.get("/crops")
def crops():
    return {"crops": shared.gallery, "saved": shared.crops_saved}


@app.get("/settings")
def get_settings():
    return {"settings": shared.settings, "classes": shared.class_names}


@app.post("/settings")
def change_settings(new: Settings):
    settings = settings_to_dict(new)
    settings["conf"] = dict(shared.settings["conf"], **settings["conf"])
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
        # a browser that closes its tab (or the server stopping) ends the connection abnormally: normal, not an error
        if shared.running:
            log.info("a browser connection to /ws ended")


def main():
    server = uvicorn.Server(uvicorn.Config(app, host=HOST, port=PORT, log_level="info", access_log=False))

    def serve():
        loop = asyncio.new_event_loop()           # this thread has no event loop yet
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(server.serve())
        except BaseException:
            log.exception("the web server stopped")

    web = threading.Thread(target=serve, name="web", daemon=True)
    web.start()
    threading.Thread(target=encoder_loop, name="encoder", daemon=True).start()

    waited = 0.0
    while not server.started and web.is_alive() and waited < 10:
        time.sleep(0.05)
        waited += 0.05
    if not server.started:
        sys.exit("the web server did not start (is port %d already in use?)" % PORT)

    try:
        pipeline()
        log.info("the video ended; the page stays up (Ctrl+C to stop)")
        while shared.running:
            time.sleep(0.5)
    except KeyboardInterrupt:
        log.info("stopping")
    except Exception:
        log.exception("the pipeline crashed")
        shared.stats = dict(shared.stats, status="error")
        try:
            while shared.running:                  # keep the page up so it can show the error
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
    finally:
        shared.running = False
        for c in (shared.cond, shared.job_cond):
            with c:
                c.notify_all()
        server.should_exit = True
        web.join(5)


if __name__ == "__main__":
    main()
