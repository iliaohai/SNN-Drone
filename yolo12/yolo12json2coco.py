import json

def xyxy2xywh(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]

def fix_coco_predictions_only(pred_path, save_path, bbox_format='xyxy', class_offset=-1):
    with open(pred_path, 'r') as f:
        preds = json.load(f)

    fixed = []
    for p in preds:
        fixed.append({
            "image_id": p["image_id"],  # 保持原样
            "category_id": int(p["category_id"]) + class_offset,  # 类别修正
            "bbox": xyxy2xywh(p["bbox"]) if bbox_format == 'xyxy' else p["bbox"],
            "score": p.get("score", p.get("conf", 1.0))
        })

    with open(save_path, 'w') as f:
        json.dump(fixed, f, indent=2)

# 示例调用
fix_predictions("runs/detect/val2/predictions.json", "runs/detect/val2/predictions.json", class_offset=1)  # 若GT类别从1开始
