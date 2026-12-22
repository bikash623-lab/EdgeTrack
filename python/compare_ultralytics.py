# from ultralytics import YOLO

# r = YOLO("models/yolo26n.pt")("data/image5.jpg", conf=0.25)[0]
# print("boxes:", r.boxes.xyxy)
# print("score:", r.boxes.conf)
# print("class:", r.boxes.cls)

import numpy as np 
n = np.eye(4)
n[0,2] = 1
n[1, 3] = 1
print(n)