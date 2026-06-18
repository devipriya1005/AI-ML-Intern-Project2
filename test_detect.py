from ultralytics import YOLO

model = YOLO(r"C:\Users\Mahes\runs\detect\train-7\weights\best.pt")

model.predict(
    source=r"C:\Users\Mahes\OneDrive\Desktop\YOLO_Project_DeviPriya\dataset\coco128\images\train2017\000000000009.jpg",
    show=True,
    save=True,
    conf=0.1
)

print("Done")