import os
from ultralytics import YOLO

os.environ['WANDB_DISABLED'] = 'true'
from ultralytics import YOLO

model = YOLO("snn_yolov8l.yaml").load('pre-models/69M_best.pt')

print(model)

#train
model.train(
    data="data.yaml",
    device=[0],
    epochs=2000,
    batch=8,
    imgsz=640,
)  
# train the model

#TEST
# model = YOLO('runs/detect/train1/weights/last.pt')  # load a pretrained model (recommended for training)
