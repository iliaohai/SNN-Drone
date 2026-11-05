import os
os.environ['WANDB_DISABLED'] = 'true'
from ultralytics import YOLO

model = YOLO("yolov8s.yaml").load('runs/detect/YOLO/YOLOv8/YOLOv8-s-VisDrone2019/best.pt')

print(model)

#train
model.train(
    data="data.yaml",
    device=[0],
    epochs=2000,
    batch=1,
    imgsz=640,
    save_json=True)
# train the model

#TEST
# model = YOLO('runs/detect/train1/weights/last.pt')  # load a pretrained model (recommended for training)

