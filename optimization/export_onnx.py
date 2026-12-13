from ultralytics import YOLO

# yolov8n = older, widely supported baseline
YOLO("yolov8n.pt").export(format="onnx", opset=12, imgsz=640, simplify=True)

# yolo26n = the newer model you've been using
YOLO("yolo26n.pt").export(format="onnx", opset=12, imgsz=640, simplify=True)