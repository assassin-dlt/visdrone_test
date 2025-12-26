# export_and_quantize.py
import torch
from ultralytics import YOLO
from onnxruntime.quantization import quantize_dynamic, QuantType

def export_fp32_onnx(model_path, output_path):
    model = YOLO(model_path)
    model.export(format="onnx", imgsz=640, dynamic=False, opset=12)
    # Ultralytics 会生成 model.onnx，重命名
    import os
    os.rename("model.onnx", output_path)
    print(f"✅ FP32 ONNX 导出至 {output_path}")

def quantize_onnx(fp32_onnx, int8_onnx):
    quantize_dynamic(
        model_input=fp32_onnx,
        model_output=int8_onnx,
        weight_type=QuantType.QUInt8
    )
    print(f"✅ INT8 量化完成！模型保存至 {int8_onnx}")

if __name__ == "__main__":
    # 第 1 周只需导出 FP32；第 3 周再运行量化
    export_fp32_onnx("runs/detect/yolov8n_visdrone_baseline/weights/best.pt", "yolov8n_visdrone_fp32.onnx")
    # quantize_onnx("yolov8n_visdrone_fp32.onnx", "yolov8n_visdrone_int8.onnx")