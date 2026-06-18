from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="../dataset/coco128.yaml",
    epochs=5,
    imgsz=640
)

print("Training Completed")