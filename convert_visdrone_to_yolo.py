# convert_visdrone_to_yolo.py
import os
import cv2
import shutil
from pathlib import Path


def convert_annotation(ann_line, img_w, img_h):
    """
    VisDrone 标注格式: <bbox_left>, <bbox_top>, <bbox_width>, <bbox_height>, <score>, <object_category>, <truncation>, <occlusion>
    YOLO 格式: <class_id> <x_center_norm> <y_center_norm> <width_norm> <height_norm>
    注意: VisDrone class_id 从 1 开始，且 0=ignored, 11=others → 我们只保留 1~10 中的有效类
    """
    parts = ann_line.strip().split(',')
    bbox_left = int(parts[0])
    bbox_top = int(parts[1])
    bbox_w = int(parts[2])
    bbox_h = int(parts[3])
    score = int(parts[4])
    cls_id = int(parts[5]) - 1  # 转为 0-based

    # 忽略无效标注（如 ignored regions, others）
    if cls_id < 0 or cls_id >= 10 or score == 0:
        return None

    # 归一化
    x_center = (bbox_left + bbox_w / 2) / img_w
    y_center = (bbox_top + bbox_h / 2) / img_h
    w_norm = bbox_w / img_w
    h_norm = bbox_h / img_h

    # 确保在 [0,1]
    x_center = max(0, min(1, x_center))
    y_center = max(0, min(1, y_center))
    w_norm = max(0, min(1, w_norm))
    h_norm = max(0, min(1, h_norm))

    return f"{cls_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}"


def main():
    # === 配置路径 ===
    visdrone_root = "data/VisDrone2019"
    output_root = "datasets/visdrone_yolo"

    splits = ["train", "val"]
    class_names = [
        "pedestrian", "people", "bicycle", "car", "van",
        "truck", "tricycle", "awning-tricycle", "bus", "motor"
    ]

    for split in splits:
        img_src = f"{visdrone_root}/images/{split}"
        ann_src = f"{visdrone_root}/annotations/{split}"
        img_dst = f"{output_root}/images/{split}"
        lbl_dst = f"{output_root}/labels/{split}"

        os.makedirs(img_dst, exist_ok=True)
        os.makedirs(lbl_dst, exist_ok=True)

        print(f"Processing {split} set...")
        for ann_file in os.listdir(ann_src):
            if not ann_file.endswith(".txt"):
                continue
            img_name = ann_file.replace(".txt", ".jpg")
            img_path = os.path.join(img_src, img_name)
            if not os.path.exists(img_path):
                continue

            # 复制图像
            shutil.copy(img_path, os.path.join(img_dst, img_name))

            # 转换标注
            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]

            with open(os.path.join(ann_src, ann_file), 'r') as f_in, \
                    open(os.path.join(lbl_dst, ann_file), 'w') as f_out:
                for line in f_in:
                    yolo_line = convert_annotation(line, w, h)
                    if yolo_line:
                        f_out.write(yolo_line + "\n")

    # 保存类别名
    with open(f"{output_root}/classes.txt", "w") as f:
        f.write("\n".join(class_names))

    print("✅ 转换完成！数据位于 datasets/visdrone_yolo/")


if __name__ == "__main__":
    main()