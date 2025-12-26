# evaluate.py
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("runs/detect/yolov8n_visdrone_baseline/weights/best.pt")
    metrics = model.val(data="visdrone.yaml", imgsz=640, batch=16, device=0)

    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"mAP50:     {metrics.box.map50:.4f}")
    # 注意：Ultralytics 默认不输出 APs（小目标 AP），需手动计算或用 COCO API
    # 后续可加：使用 pycocotools 计算 APs