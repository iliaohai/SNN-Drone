from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# 替换为你验证集的 ground truth COCO 格式标注文件路径
gt_json_path = "datasets/VisDrone2019/annotations/instances_val.json"

# Ultralytics 会自动保存预测 json 在 predict_json/predictions.json
dt_json_path = "runs/detect/val57/predictions.json"

# 加载 ground truth 和 预测结果
coco_gt = COCO(gt_json_path)
coco_dt = coco_gt.loadRes(dt_json_path)

# 评估
coco_eval = COCOeval(coco_gt, coco_dt, iouType='bbox')
coco_eval.evaluate()
coco_eval.accumulate()
coco_eval.summarize()

# 单独提取小、中、大目标 AP
ap_small = coco_eval.stats[3]
ap_medium = coco_eval.stats[4]
ap_large = coco_eval.stats[5]

print(f"AP_small: {ap_small:.3f}")
print(f"AP_medium: {ap_medium:.3f}")
print(f"AP_large: {ap_large:.3f}")
