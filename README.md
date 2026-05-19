# labelme标注转换为 YOLOv8数据训练集
# 羽毛球 shuttlecock 数据集处理

本仓库包含用于将 LabelMe 标注格式的羽毛球数据集转换为 YOLOv8 格式的脚本，专为姿态估计任务设计。

## 概述

该数据集包含羽毛球图像及其标注信息，具体如下：



*   **球身（Shuttle）**：羽毛球的主要 bounding box

*   **头部（Head）**：羽毛球的前端 / 尖端点

*   **尾部（Back）**：羽毛球的后端 / 根部点

## 脚本说明

### 1. `convert_labelme_to_yolov8.py`

**用途**：将 LabelMe JSON 标注文件转换为 YOLOv8 姿态估计格式。

**核心功能**：



*   将 LabelMe 的边界框和点标注转换为 YOLOv8 格式

*   处理关键点的可见性标记（可见 / 不可见）

*   将坐标归一化到 \[0,1] 范围

*   生成包含关键点坐标和可见性的姿态估计标签

**输入格式**：带有以下标签的 LabelMe JSON 文件：



*   `shuttle`：羽毛球周围的边界框

*   `head`/`head_n`：前端点（`_n` 后缀表示不可见点）

*   `back`/`back_n`：后端点（`_n` 后缀表示不可见点）

**输出格式**：YOLOv8 姿态估计标签：



```
0 \<cx> \<cy> \<w> \<h> \<head\_x> \<head\_y> \<head\_v> \<back\_x> \<back\_y> \<back\_v>
```

其中：



*   `0`：羽毛球的类别 ID

*   `cx, cy, w, h`：归一化的边界框坐标

*   `head_x, head_y, head_v`：头部关键点坐标及可见性

*   `back_x, back_y, back_v`：尾部关键点坐标及可见性

### 2. `segment.py`

**用途**：将处理后的数据集拆分为训练集和验证集，并生成所需的 YAML 配置文件。

**核心功能**：



*   按 80% 训练集 / 20% 验证集的比例拆分数据集

*   创建适用于 YOLOv8 训练的目录结构

*   生成 `dataset.yaml` 配置文件

*   确保图像与标签文件匹配

**输出结构**：



```
yolov8\_output/

├── train/

│   ├── images/

│   └── labels/

├── val/

│   ├── images/

│   └── labels/

├── images/

├── labels/

└── dataset.yaml
```

## 数据处理流程

### 步骤 1：数据收集



*   收集羽毛球图像

*   使用 LabelMe 进行标注，标签要求如下：


    *   `shuttle`：在羽毛球周围绘制边界框

    *   `head`：标记前端 / 尖端点

    *   `back`：标记后端 / 根部点

    *   对不可见的关键点使用 `_n` 后缀（例如 `head_n`、`back_n`）

### 步骤 2：格式转换



```
python convert\_labelme\_to\_yolov8.py
```

该脚本：



*   从 `shuttle_byhand/shuttle_img/` 读取 LabelMe JSON 文件

*   将标注转换为 YOLOv8 姿态格式

*   输出到 `yolov8_output/labels/`

### 步骤 3：数据集拆分



```
python segment.py
```

该脚本：



*   将图像和标签拆分为训练集 / 验证集

*   创建合适的目录结构

*   生成 `dataset.yaml` 配置文件

### 步骤 4：训练准备

生成的 `dataset.yaml` 包含以下内容：



```
names: \['shuttle']

nc: 1

kpt\_shape: \[2, 3]      # 2 个关键点，每个包含（x, y, v）

skeleton: \[\[0, 1]]      # 头部与尾部相连

train: \<train\_path>

val: \<val\_path>
```

## 数据集结构

### 原始数据



*   **位置**：`shuttle_byhand/shuttle_img/`

*   **格式**：图像（.jpg）+ LabelMe 标注（.json）

*   **总量**：54 张带标注的图像

### 处理后数据



*   **位置**：`yolov8_output/`

*   **格式**：YOLOv8 姿态估计格式

*   **拆分情况**：


    *   训练集：41 张图像（80%）

    *   验证集：9 张图像（20%）

## 使用方法



1.  **安装依赖**：



```
pip install pyyaml pathlib
```



1.  **运行转换脚本**：



```
python convert\_labelme\_to\_yolov8.py
```



1.  **拆分数据集**：



```
python segment.py
```



1.  **训练 YOLOv8 模型**：



```
yolo pose train data=dataset.yaml model=yolov8n-pose.pt epochs=100
```

## 文件说明



*   `convert_labelme_to_yolov8.py`：主要转换脚本

*   `segment.py`：数据集拆分和配置脚本

*   `shuttle_byhand/shuttle_img/`：源 LabelMe 标注文件

*   `yolov8_output/`：处理后的 YOLOv8 数据集

*   `badminton.v1i.yolov8/`：替代数据集格式

*   `BasicsOfArtificialIntelligense.v2i.yolov8/`：另一种数据集格式

## 注意事项



*   脚本默认适配 Windows 路径，其他操作系统需调整路径

*   确保所有图像都有对应的 LabelMe 标注文件

*   姿态估计模型将预测羽毛球的位置和关键点位置

*   关键点可见性标记有助于处理被遮挡或部分可见的羽毛球

## 输出格式详情

每条标注的 YOLOv8 姿态格式如下：



```
\<class\_id> \<bbox\_cx> \<bbox\_cy> \<bbox\_w> \<bbox\_h> \<kpt1\_x> \<kpt1\_y> \<kpt1\_v> \<kpt2\_x> \<kpt2\_y> \<kpt2\_v>
```

其中：



*   `class_id`：羽毛球为 0

*   `bbox_*`：归一化的边界框坐标

*   `kpt*_x, kpt*_y`：归一化的关键点坐标

*   `kpt*_v`：关键点可见性（1 = 可见，0 = 不可见）

> （注：文档部分内容可能由 AI 生成）