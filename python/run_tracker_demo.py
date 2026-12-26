import os
import sys
import time
import cv2
import numpy as np 
import onnxruntime as ort

from postprocess import postprocess 
from tracker import Tracker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project folder
MODEL = os.path.join(ROOT, "models", "yolo26n.onnx")
SOURCE = sys.argv[1] if len(sys.argv) > 1 else "0" # "0" = camera or a video file path
OUT = os.path.join(ROOT, "runs", "tracked.mp4")   # runs/ is gitignored
os.makedirs(os.path.dirname(OUT), exist_ok=True)

def letterbox(frame, size=640):
    h, w = frame.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = round(w * scale), round(h * scale)
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = cv2.resize(frame, (new_w, new_h))
    return canvas, scale, pad_x, pad_y

sess = ort.InferenceSession(MODEL)
input_name = sess.get_inputs()[0].name
tracker = Tracker()

cap = cv2.VideoCapture(int(SOURCE) if SOURCE.isdigit() else SOURCE)
ok, frame = cap.read()
if not ok:
    sys.exit("could not read from source: %s" % SOURCE)
h, w = frame.shape[:2]
writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))


frames, t_total = 0, 0.0
try:
    while ok:
        t0 = time.time()
        
        canvas, scale, pad_x, pad_y = letterbox(frame)
        x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = x.transpose(2, 0, 1)[None]
        out = sess.run(None, {input_name: x})[0]
        boxes, scores, class_ids = postprocess(out, scale, pad_x, pad_y, w, h, conf_threshold=0.55, iou_threshold=0.25)
        for b in boxes:                                  # raw detections, thin white
            cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 255, 255), 1)

        tracks = tracker.update(boxes, scores, class_ids)
        if frames % 30 == 0:
            print("frame", frames, "detections", len(boxes), "tracks alive", len(tracker.tracks), "shown", len(tracks))
        
        t_total += time.time() - t0
        frames += 1
        
        for (tid, x1, y1, x2, y2, cls, score) in tracks:
            color = ((tid * 37) % 255, (tid * 91) % 255, (tid % 53) % 255)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
            cv2.putText(frame, "ID %d cls %d" % (tid, cls), (int(x1), max(int(y1) - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        writer.write(frame)
        cv2.imshow("tracker (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        ok, frame = cap.read()

except KeyboardInterrupt:
    pass

finally:
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print("frame: %d average pipeline: %.1f ms (%.1f FPS)" %
        (frames, 1000 * t_total / max(frames, 1), frames / max(t_total, 1e-9)))
    print("saved", OUT)
        