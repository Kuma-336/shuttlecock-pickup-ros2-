# Training — Shuttlecock Detection Model

> 羽毛球检测模型训练流程 | YOLOv8 Segmentation & Pose

---

## Overview / 概述

This directory contains scripts for preparing datasets and training YOLOv8 models (segmentation and pose) for shuttlecock detection, as well as the final trained model ready for deployment.

本目录包含数据集准备、YOLOv8 模型训练（分割与姿态）的脚本，以及可直接部署的最终训练模型。

---

## Final Model / 最终模型

| File | Description |
|---|---|
| `yolov8s-seg.pt` | **Final trained model. / 最终训练模型。** Load this directly in `yolo8_detector.py` via the `weight_path` parameter. / 直接通过 `weight_path` 参数加载到 `yolo8_detector.py` 中使用。 |

If you just want to run the detection system without retraining, copy `yolov8s-seg.pt` to your deployment environment and skip to the `detection_navigation/` directory.

如果无需重新训练，直接将 `yolov8s-seg.pt` 复制到部署环境，然后参考 `detection_navigation/` 目录使用。

---

## Files / 训练脚本说明

| File | Description |
|---|---|
| `convert_labelme_to_yolov8.py` | Convert single-format LabelMe annotations to YOLOv8 seg labels / 单格式标注转换 |
| `convert_labelme_to_yolov8_dual.py` | Convert to both seg and pose datasets at once / 同时输出分割和姿态两份数据集 |
| `convert_labelme_to_yolov8_multi.py` | CLI-based converter, supports both seg and pose — **recommended** / 推荐，支持命令行参数 |
| `segment.py` | Split image/label pairs into train / val sets / 切分训练集和验证集 |
| `prepare_and_train_seg.py` | One-shot: split dataset + launch seg training / 一键切分+训练 |
| `train_seg.py` | Train YOLOv8 segmentation model / 训练分割模型 |
| `train_pose.py` | Train YOLOv8 pose (keypoint) model, auto-exports ONNX / 训练姿态模型，自动导出 ONNX |

---

## Annotation Format / 标注格式

Use **LabelMe** to annotate images. Two annotation styles are supported:

使用 **LabelMe** 进行标注，支持两种标注形态：

- **Visible head / 可见球头：** `shuttlecock` (polygon) + `head` (circle)
- **Invisible head / 不可见球头：** `head_n` (circle, estimated) + `shuttlecock_tail` (circle)

---

## Workflow / 训练流程

```
1. Annotate images with LabelMe
   使用 LabelMe 完成图像标注

2. Convert annotations (recommended)
   转换标注格式（推荐）

   python convert_labelme_to_yolov8_multi.py --src <labelme_dir> --dst yolov8_dataset

3. Split dataset
   切分数据集

   python segment.py

4a. Train segmentation model
    训练分割模型

    python train_seg.py --data yolov8_dataset_seg/seg.yaml --weights yolov8s-seg.pt --epochs 100

4b. Train pose model (optional)
    训练姿态模型（可选）

    python train_pose.py --data yolov8_dataset_pose/pose.yaml --weights yolov8n-pose.pt --epochs 100

5. Copy best.pt to detection_navigation/ for deployment
   将 best.pt 复制到 detection_navigation/ 目录进行部署
```

---

## Key Parameters / 关键参数

| Parameter | Default | Description |
|---|---|---|
| `--weights` | `yolov8s-seg.pt` | Base model for fine-tuning / 微调用的基础权重 |
| `--imgsz` | `640` | Input image size / 输入图像尺寸 |
| `--epochs` | `100` | Training epochs / 训练轮数 |
| `--batch` | `-1` (auto) | Batch size / 批大小 |

---

## Notes / 注意事项

- Model performance depends on dataset diversity. Collect samples under various lighting conditions and shuttlecock orientations (upright and lying).
- 模型效果取决于数据集多样性，建议在不同光照条件和摆放姿态（直立与侧卧）下采集数据。
- Training outputs (`best.pt`, `best.onnx`) are saved under the `runs/` directory in the project root.
- 训练输出（`best.pt`、`best.onnx`）保存在项目根目录的 `runs/` 文件夹下。
