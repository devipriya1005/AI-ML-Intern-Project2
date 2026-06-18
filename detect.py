from ultralytics import YOLO

model = YOLO("../runs/detect/train-7/weights/best.pt")

results = model.predict(
    source="../dataset/coco128/images/train2017",
    save=True,
    conf=0.25
)

print("Detection Completed")