import os
import sys
import time
import cv2
import numpy as np

from postprocess import postprocess
from tracker import Tracker
from backend import load_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project folder
BACKEND = os.environ.get("BACKEND", "onnx")          # "onnx" (Mac) or "trt" (Nano)
SHOW = os.environ.get("SHOW", "1") == "1"            # SHOW=0: no window (SSH, no monitor)
MODEL = os.path.join(ROOT, "models",
                     "yolo26n.onnx" if BACKEND == "onnx" else "yolov8n_fp16.engine")
SOURCE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "test.mp4")  # "0" = camera or a video file path
OUT = os.path.join(ROOT, "runs", "tracked.mp4")   # runs/ is gitignored
os.makedirs(os.path.dirname(OUT), exist_ok=True)
CROP = (450, 0, 1450, 1080)    # x1, y1, x2, y2 in full-frame pixels; None = no crop
ALLOWED = {0, 1, 2, 3, 5, 7}


def letterbox(frame, size=640):
    h, w = frame.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = round(w * scale), round(h * scale)
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = cv2.resize(frame, (new_w, new_h))
    return canvas, scale, pad_x, pad_y


print("BACKEND:", BACKEND, "MODEL:", MODEL)
model = load_model(BACKEND, MODEL)
tracker = Tracker()

cap = cv2.VideoCapture(int(SOURCE) if SOURCE.isdigit() else SOURCE)
ok, frame = cap.read()
if not ok:
    sys.exit("could not read from source: %s" % SOURCE)
h, w = frame.shape[:2]
writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))

heights = []
frames, t_total = 0, 0.0
try:
    while ok:
        t0 = time.time()

        if CROP:
            cx1, cy1, cx2, cy2 = CROP
            view = frame[cy1:cy2, cx1:cx2]
        else:
            cx1, cy1 = 0, 0
            view = frame
        vh, vw = view.shape[:2]
        canvas, scale, pad_x, pad_y = letterbox(view)
        x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = x.transpose(2, 0, 1)[None]
        out = model.infer(x)
        boxes, scores, class_ids = postprocess(out, scale, pad_x, pad_y, vw, vh,
                                               conf_threshold=0.3, iou_threshold=0.5)
        keep = [i for i, c in enumerate(class_ids) if int(c) in ALLOWED]
        boxes, scores, class_ids = boxes[keep], scores[keep], class_ids[keep]
        if len(boxes):
            boxes[:, [0, 2]] += cx1
            boxes[:, [1, 3]] += cy1

        if CROP:
            cv2.rectangle(frame, (cx1, cy1), (CROP[2], CROP[3]), (0, 255, 255), 2)
        for b in boxes:                                  # raw detections, thin white
            cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 255, 255), 1)

        tracks = tracker.update(boxes, scores, class_ids)
        for (tid, x1, y1, x2, y2, cls, score) in tracks:
            heights.append((y2 - y1) * scale)   # height as the model sees it
        if frames % 30 == 0:
            print("frame", frames, "detections", len(boxes), "tracks alive", len(tracker.tracks), "shown", len(tracks))

        t_total += time.time() - t0
        frames += 1

        for (tid, x1, y1, x2, y2, cls, score) in tracks:
            color = ((tid * 37) % 255, (tid * 91) % 255, (tid * 53) % 255)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
            cv2.putText(frame, "ID %d cls %d" % (tid, cls), (int(x1), max(int(y1) - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        writer.write(frame)
        if SHOW:
            cv2.imshow("tracker (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        ok, frame = cap.read()

except KeyboardInterrupt:
    pass

finally:
    cap.release()
    writer.release()
    if SHOW:
        cv2.destroyAllWindows()
    print("frame: %d average pipeline: %.1f ms (%.1f FPS)" %
          (frames, 1000 * t_total / max(frames, 1), frames / max(t_total, 1e-9)))
    print("saved", OUT)
    print("total IDs created:", tracker.next_id - 1)
    if heights:
        hs = sorted(heights)
        print("model-input box height px: min %.0f, 5%% %.0f, median %.0f"
              % (hs[0], hs[len(hs) // 20], hs[len(hs) // 2]))
