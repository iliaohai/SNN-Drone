import os
import json
from glob import glob
from PIL import Image
from tqdm import tqdm
from pathlib import Path

def yolo2coco_val(
    img_dir='datasets/UAVDT/images/val2017',
    label_dir='datasets/UAVDT/labels/val2017',
    class_names=[
        'Car', 'Truck', 'Bus'
    ],
    output_json='datasets/UAVDT/annotations/instances_val.json'
):
    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": i, "name": name} for i, name in enumerate(class_names)]
    }

    image_files = sorted(glob(os.path.join(img_dir, '*.jpg')))
    ann_id = 0

    for img_path in tqdm(image_files, desc="Converting with stem-based image_id"):
        filename = os.path.basename(img_path)
        label_path = os.path.join(label_dir, filename).replace('.jpg', '.txt')
        image_id = Path(img_path).stem  # 使用文件名（去掉扩展名）作为 image_id

        try:
            with Image.open(img_path) as img:
                w, h = img.size
        except:
            continue

        coco["images"].append({
            "file_name": filename,
            "id": image_id,
            "width": w,
            "height": h
        })

        if not os.path.exists(label_path):
            continue

        with open(label_path, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id, xc, yc, bw, bh = map(float, parts)
                x = (xc - bw / 2) * w
                y = (yc - bh / 2) * h
                box_w = bw * w
                box_h = bh * h
                coco["annotations"].append({
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": int(cls_id),
                    "bbox": [x, y, box_w, box_h],
                    "area": box_w * box_h,
                    "iscrowd": 0
                })
                ann_id += 1

    # 保存转换后的 COCO 格式 ground truth
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, 'w') as f:
        json.dump(coco, f, indent=2)
    print(f"COCO format JSON saved to {output_json}")


# 执行转换
if __name__ == "__main__":
    yolo2coco_val()
