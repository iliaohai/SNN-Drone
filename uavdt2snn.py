import os 
import cv2
import numpy as np
from tqdm import tqdm

def img_to_events(prev_img, curr_img, threshold=5):
    """
    将两帧光学图像转换为神经形态图像 (事件差分)
    - prev_img: 前一帧
    - curr_img: 当前帧
    - threshold: 像素强度变化阈值
    """
    prev_gray = cv2.cvtColor(prev_img, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_img, cv2.COLOR_BGR2GRAY)

    # 帧差
    diff = curr_gray.astype(np.int16) - prev_gray.astype(np.int16)

    # 初始化神经形态图 (背景=127)
    event_img = np.ones_like(curr_gray, dtype=np.uint8) * 127
    event_img[diff > threshold] = 255  # 正事件
    event_img[diff < -threshold] = 0   # 负事件

    return event_img

def convert_uavdt_to_events(img_dir, out_dir, T=1, threshold=5):
    """
    将 UAVDT 光学图像序列转换为神经形态数据集
    - img_dir: 输入图像文件夹
    - out_dir: 输出保存路径
    - T: 时间窗口帧数
    - threshold: 差分阈值
    """
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    # 获取排序后的图像文件
    img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])

    # 按前缀分组（如 M0101_000001.jpg → 前缀 M0101）
    groups = {}
    for f in img_files:
        prefix = f.split('_')[0]   # 下划线前的部分作为组
        groups.setdefault(prefix, []).append(f)

    print(f"Found {len(groups)} video sequences")

    # 遍历每个前缀组
    for prefix, files in groups.items():
        files = sorted(files)  # 保证按帧排序
        img_paths = [os.path.join(img_dir, f) for f in files]

        print(f"Converting sequence {prefix} with {len(img_paths)} frames, T={T}")

        for i in tqdm(range(len(img_paths) - T)):
            frames = [cv2.imread(img_paths[i + j]) for j in range(T)]

            # 累积事件
            event_accum = np.ones_like(cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)) * 127
            for j in range(1, T):
                event_img = img_to_events(frames[j - 1], frames[j], threshold)
                event_accum[event_img == 255] = 255
                event_accum[event_img == 0] = 0

            # 输出文件名使用最后一帧的原始名字
            out_name = os.path.basename(img_paths[i + T - 1])
            out_path = os.path.join(out_dir, out_name)

            cv2.imwrite(out_path, event_accum)

    print(f"Done! Event dataset saved to {out_dir}")

# 示例用法
if __name__ == "__main__":
    input_dir = "datasets/UAVDT/images/val2017"
    output_dir = "datasets/UAVDT-SNN/images/val2017"
    convert_uavdt_to_events(input_dir, output_dir, T=4, threshold=4)
