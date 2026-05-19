import os
import random
import yaml
from pathlib import Path
import shutil

# 文件夹路径
image_dir = Path("D:/AI/ultralytics-8.3.159/datasets/yolov8_output/images")
label_dir = Path("D:/AI/ultralytics-8.3.159/datasets/yolov8_output/labels")

# 切分比例
train_ratio = 0.8
val_ratio = 0.2

# 获取图像和标签文件
image_files = list(image_dir.glob("*.jpg"))  # 假设图像是jpg格式
label_files = [label_dir / (img.stem + ".txt") for img in image_files]

# 检查图像和标签是否匹配
assert all(lbl.exists() for lbl in label_files), "有些标签文件不存在，确保每张图片都有标签文件"

# 打乱数据集
combined = list(zip(image_files, label_files))
random.shuffle(combined)

# 按比例分割数据集
total = len(combined)
train_size = int(total * train_ratio)
train_data = co.mbined[:train_size]
val_data = combined[train_size:]

# 创建训练集和验证集文件夹
base = Path("D:/AI/ultralytics-8.3.159/datasets/yolov8_output")
train_image_dir = base / "train" / "images"
train_label_dir = base / "train" / "labels"
val_image_dir = base / "val" / "images"
val_label_dir = base / "val" / "labels"

# 创建目录结构
for d in [train_image_dir, train_label_dir, val_image_dir, val_label_dir]:
    d.mkdir(parents=True, exist_ok=True)

# 复制文件到对应文件夹
for img, lbl in train_data:
    shutil.copy(img, train_image_dir / img.name)
    shutil.copy(lbl, train_label_dir / lbl.name)

for img, lbl in val_data:
    shutil.copy(img, val_image_dir / img.name)
    shutil.copy(lbl, val_label_dir / lbl.name)

# 生成 dataset.yaml 文件内容
dataset = {
    'names': ['shuttle'],
    'nc': 1,
    'kpt_shape': [2, 3],         # 2 个关键点，每个关键点 (x, y, v)
    'skeleton': [[0, 1]],        # keypoint 0 (head) 与 keypoint 1 (back) 连接
    'train': str(train_image_dir.resolve()),
    'val': str(val_image_dir.resolve())
}

# 写入 YAML
yaml_path = base / 'dataset.yaml'
with open(yaml_path, 'w', encoding='utf-8') as f:
    yaml.dump(dataset, f, allow_unicode=True, default_flow_style=False)

print(f"已生成 dataset.yaml：{yaml_path}")
