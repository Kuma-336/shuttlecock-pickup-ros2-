# -*- coding: utf-8 -*-
# 训练 YOLOv8 分割模型（使用 yolov8_dataset_seg/seg.yaml）

from pathlib import Path
import argparse
import torch
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=str, required=True, help='seg.yaml 路径')
    ap.add_argument('--weights', type=str, default='yolov8n-seg.pt', help='预训练权重')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=-1)     # -1 = 自动
    ap.add_argument('--device', type=str, default=None)  # 例: "0", "cpu"
    ap.add_argument('--project', type=str, default=None) # 输出目录（默认为 ./runs/segment）
    args = ap.parse_args()

    model = YOLO(args.weights)
    results = model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device or (0 if torch.cuda.is_available() else 'cpu'),
        project=args.project,
        name='seg',
        pretrained=True,
        seed=42,
        val=True,
        verbose=True,
    )
    best = Path(results.save_dir) / 'weights' / 'best.pt'
    print(f'[SEG] 完成，best权重：{best}')

if __name__ == '__main__':
    main()
