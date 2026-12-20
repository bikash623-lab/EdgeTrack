import cv2
import numpy as np 
import onnxruntime as ort
from postprocess import postprocess

sess = ort.InferenceSession("models/yolo26n.onnx")
input_name = sess.get_inputs()[0].name


orig = cv2.imread("data/image5.jpg")
orig_h, orig_w = orig.shape[:2]

# letterbox: shrink to fit 640x640, keep aspect ratio, fill the rest with gray
scale = min(640 / orig_w, 640 / orig_h)
new_w, new_h = round(orig_w * scale), round(orig_h * scale)
pad_x, pad_y = (640 - new_w) // 2, (640 - new_h) // 2
canvas = np.full((640,640,3), 114, dtype=np.uint8)
canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = cv2.resize(orig, (new_w, new_h))
print("scale", round(scale, 3), "pad_x", pad_x, "pad_y", pad_y)

x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
x = x.transpose(2, 0, 1)[None]
out = sess.run(None, {input_name: x}) [0]

boxes, scores, class_ids = postprocess(out, scale, pad_x, pad_y, orig_w, orig_h)

for b, s, c in zip(boxes, scores, class_ids):
    print("class", c, "scores", s, round(float(s), 2), "boxes", b)
    x1, y1, x2, y2 = [int(v) for v in b]
    cv2.rectangle(orig, (x1, y1), (x2, y2), (0, 255, 0), 4)
    cv2.putText(orig, "%d %.2f" % (c, s), (x1, max(y1 - 10, 30)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

cv2.imwrite("peek_result.jpg", orig)
print("saved peek_result.jpg")
    
    


