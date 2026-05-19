# -*- coding: utf-8 -*-
# 训练 YOLOv8 关键点模型（使用 yolov8_dataset_pose/pose.yaml）
# 训练后自动导出 ONNX（供推理节点使用）

from pathlib import Path
import argparse
import torch
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=str, required=True, help='pose.yaml 路径')
    ap.add_argument('--weights', type=str, default='yolov8n-pose.pt', help='预训练权重')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=-1)
    ap.add_argument('--device', type=str, default=None)      # 例: "0", "cpu"
    ap.add_argument('--project', type=str, default=None)     # 输出目录（默认为 ./runs/pose）
    ap.add_argument('--no-onnx', action='store_true', help='不导出 ONNX')
    args = ap.parse_args()

    model = YOLO(args.weights)
    results = model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device or (0 if torch.cuda.is_available() else 'cpu'),
        project=args.project,
        name='pose',
        pretrained=True,
        seed=42,
        val=True,
        verbose=True,
    )

    best_pt = Path(results.save_dir) / 'weights' / 'best.pt'
    print(f'[POSE] 完成，best权重：{best_pt}')

    if not args.no_onnx:
        print('[POSE] 导出 ONNX...')
        y = YOLO(str(best_pt))
        onnx_file = y.export(format='onnx', opset=12, dynamic=True)  # 返回导出文件路径
        print('[POSE] ONNX 已导出：', onnx_file)

if __name__ == '__main__':
    main()
