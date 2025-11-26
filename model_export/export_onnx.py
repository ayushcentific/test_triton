from ultralytics import YOLO

model = YOLO("yolov5su.pt")

model.export(
    format="onnx",
    imgsz=640,
    batch=1,       
    device=0,
    dynamic=True,      
    opset=13,
    simplify=True,
)