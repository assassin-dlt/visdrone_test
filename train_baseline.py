# train_baseline.py
from ultralytics import YOLO

if __name__ == "__main__":
    # 加载预训练模型
    model = YOLO("yolov8n.pt")

    # 训练（GTX 1080 建议 batch=16, imgsz=640）
    results = model.train(
        data="visdrone.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        name="yolov8n_visdrone_baseline",
        device=0,
        amp=False,  # GTX 1080 不支持高效 AMP
        cache=False,
        workers=4
    )
    print("✅ 训练完成！结果保存在 runs/detect/yolov8n_visdrone_baseline/")