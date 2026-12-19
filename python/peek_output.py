import cv2
import numpy as np 
import onnxruntime as ort
from postprocess import decode, nms

sess = ort.InferenceSession("models/yolo26n.onnx")
input_name = sess.get_inputs()[0].name


img = cv2.imread("data/image5.jpg")
img = cv2.resize(img, (640,640))

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
x = img.astype(np.float32) / 255.0
x = x.transpose(2, 0, 1)[None]

out = sess.run(None, {input_name: x}) [0]
print("raw shape:", out.shape)

boxes, scores, class_ids = decode(out)
print(boxes.shape)
keep = nms(boxes.tolist(), scores.tolist(), class_ids.tolist(), 0.5)

print(len(boxes), "before NMS ->", len(keep), "after NMS")


for i in keep:
    print("class", class_ids[i], "score", round(float(scores[i]), 2), "box", boxes[i])