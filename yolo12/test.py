import os
os.environ['WANDB_DISABLED'] = 'true'
from ultralytics import YOLO

model = YOLO('runs/detect/train26/weights/last.pt')
print(model)

model.val(data="data.yaml",
          device=[0],
          batch=64,
          imgsz=640,
          save_json=True)
