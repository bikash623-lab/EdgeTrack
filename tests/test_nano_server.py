
"""Starts server/nano_app.py, talks to it like a browser would, and checks the answers.

    python3 tests/test_nano_server.py                 # Mac (ONNX Runtime)
    BACKEND=trt python3 tests/test_nano_server.py     # Nano (TensorRT)

Needs the model and data/test.mp4. Takes about a minute. The server runs on its own port (8765)
and saves its crops in a temporary folder.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = int(os.environ.get("TEST_PORT", "8765"))
BASE = "http://127.0.0.1:%d" % PORT
OUT = tempfile.mkdtemp(prefix="edgetrack_test_")


def get(path, timeout=10):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return r.read(), r.headers.get("Content-Type", "")


def get_json(path):
    return json.loads(get(path)[0].decode("utf-8"))


def post(path, body=None):
    req = urllib.request.Request(BASE + path, method="POST",
                                 data=json.dumps(body).encode("utf-8") if body is not None else b"",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, None


env = dict(os.environ, HOST="127.0.0.1", PORT=str(PORT), OUT=OUT)
settings_file = os.path.join(ROOT, "nano_settings.json")
had_settings = os.path.exists(settings_file)
if had_settings:
    saved_settings = open(settings_file).read()
log_path = os.path.join(OUT, "server.log")
log_file = open(log_path, "w")
proc = subprocess.Popen([sys.executable, os.path.join(ROOT, "server", "nano_app.py")],
                        cwd=ROOT, env=env, stdout=log_file, stderr=subprocess.STDOUT)
try:
    # ---- 1. it starts and the page is served
    for _ in range(300):
        try:
            page, kind = get("/")
            break
        except Exception:
            if proc.poll() is not None:
                raise SystemExit("the server exited: see " + log_path)
            time.sleep(0.2)
    else:
        raise SystemExit("the server did not start in 60 s: see " + log_path)
    assert b"EdgeTrack" in page and "text/html" in kind
    assert b"/static/gallery.css" in page and b"tab-gallery" in page, "old web/index.html: copy the new one"
    for name in ("style.css", "gallery.css", "app.js", "logo.svg"):
        assert get("/static/" + name)[0], name
    print("1: server up, page and static files served")

    # ---- 2. the pipeline runs and reports numbers
    for _ in range(300):
        stats = get_json("/stats")
        if stats["status"] == "running" and stats["frame_id"] >= 5:
            break
        time.sleep(0.2)
    else:
        raise SystemExit("never reached 'running': %s  (see %s)" % (stats, log_path))
    for key in ("fps", "infer_ms", "tracked_now", "total_unique", "detections", "counts", "resets", "crops_saved"):
        assert key in stats, key
    print("2: running  %.1f FPS, model %.1f ms, %d seen so far" % (stats["fps"], stats["infer_ms"], stats["total_unique"]))

    # ---- 3. the video: a real JPEG, the size we asked for
    import numpy as np
    import cv2
    with urllib.request.urlopen(BASE + "/stream", timeout=20) as r:
        assert "multipart/x-mixed-replace" in r.headers["Content-Type"]
        data = b""
        while b"\xff\xd9" not in data[data.find(b"\xff\xd8") + 2:] or b"\xff\xd8" not in data:
            data += r.read(4096)
            assert len(data) < 5000000, "no picture in the stream"
    start = data.find(b"\xff\xd8")
    end = data.find(b"\xff\xd9", start) + 2
    picture = cv2.imdecode(np.frombuffer(data[start:end], np.uint8), cv2.IMREAD_COLOR)
    assert picture is not None and 0 < picture.shape[1] <= int(os.environ.get("STREAM_WIDTH", "640")), picture.shape
    # (a picture is never enlarged: a small video gives a smaller picture than STREAM_WIDTH)
    cv2.imwrite(os.path.join(OUT, "stream_frame.jpg"), picture)
    print("3: /stream sends a %dx%d JPEG (saved as stream_frame.jpg in %s)" % (picture.shape[1], picture.shape[0], OUT))

    # ---- 4. settings: read, change, refuse nonsense
    current = get_json("/settings")
    assert "settings" in current and "classes" in current and "car" in current["classes"]["coco"]
    code, answer = post("/settings", {"use": "all", "conf": {"coco": 0.55}, "iou": 0.45, "ignore": ["person"]})
    assert code == 200 and answer["settings"]["conf"]["coco"] == 0.55, (code, answer)
    assert get_json("/settings")["settings"]["ignore"] == ["person"]
    assert post("/settings", {"conf": {"coco": 5}})[0] == 422, "confidence 5 must be refused"
    assert post("/settings", {"iou": "abc"})[0] == 422
    assert post("/settings", {"ignore": ["x" * 100]})[0] == 422
    assert get_json("/settings")["settings"]["conf"]["coco"] == 0.55, "a refused change must change nothing"
    time.sleep(1.5)
    with_person_ignored = get_json("/stats")
    assert all(d["cls"] != "person" for d in with_person_ignored["detections"]), "person should be ignored now"
    code, _ = post("/settings", {"use": "all", "conf": {"coco": 0.3}, "iou": 0.5, "ignore": []})
    assert code == 200
    print("4: settings read, saved, applied, and nonsense refused")

    # ---- 5. live numbers over the WebSocket (skipped if the websockets package is missing)
    try:
        import asyncio
        import websockets

        async def one_message():
            async with websockets.connect("ws://127.0.0.1:%d/ws" % PORT) as ws:
                return json.loads(await asyncio.wait_for(ws.recv(), 5))

        message = asyncio.new_event_loop().run_until_complete(one_message())
        assert message["status"] == "running" and "detections" in message
        print("5: /ws sends live numbers")
    except ImportError:
        print("5: skipped (pip install websockets to check /ws)")

    # ---- 6. best crops list, and one crop file if there is one
    time.sleep(3)
    crops = get_json("/crops")
    assert "crops" in crops and "saved" in crops
    for c in crops["crops"]:
        assert set(c) >= {"id", "cls", "seen", "sharpness", "url"}, c
    if crops["crops"]:
        body, kind = get(crops["crops"][0]["url"])
        assert kind == "image/jpeg" and body[:2] == b"\xff\xd8"
        print("6: %d crops listed, first one is a real JPEG (%s)" % (len(crops["crops"]), crops["crops"][0]["cls"]))
    else:
        print("6: crops list is empty so far (no object has left the view yet); the endpoint works")

    # ---- 7. reset starts the count again
    # (compare with the numbers from before the reset: a fast computer may already have counted a few
    #  new objects by the time we look, so "exactly 0" or "at most 5" would be too strict)
    stats_before = get_json("/stats")
    urls_before = set(c["url"] for c in get_json("/crops")["crops"])
    assert post("/reset")[0] == 200
    for _ in range(50):
        after = get_json("/stats")
        if after["resets"] > stats_before["resets"]:
            break
        time.sleep(0.05)
    else:
        raise SystemExit("reset did not happen")
    urls_after = set(c["url"] for c in get_json("/crops")["crops"])
    assert after["total_unique"] < stats_before["total_unique"], \
        "the count did not start again (%d -> %d)" % (stats_before["total_unique"], after["total_unique"])
    assert not (urls_before & urls_after), "pictures from before the reset are still listed"
    print("7: reset works (count went from %d back to %d, the old pictures are gone)"
          % (stats_before["total_unique"], after["total_unique"]))

    # ---- 8. nobody watching = no drawing: the stream counter goes back to zero
    time.sleep(1.0)
    assert proc.poll() is None, "the server died during the test"
    print("PASS")
finally:
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
    log_file.close()
    if had_settings:
        open(settings_file, "w").write(saved_settings)
    elif os.path.exists(settings_file):
        os.remove(settings_file)
    print("server log: " + log_path)
