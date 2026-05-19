# Detection & Navigation — Shuttlecock Pickup Robot

> 羽毛球自动识别 · 导航 · 拾取 | ROS2 + YOLOv8

---

## Overview / 概述

This directory contains ROS2 Python scripts for autonomous shuttlecock detection, navigation, and robotic arm pickup. The system uses a YOLOv8 segmentation model to detect shuttlecocks, estimates their 3D pose, navigates the robot to the target, and triggers the robotic arm to pick it up.

本目录为羽毛球自动识别导航并拾取系统的运行脚本，基于 ROS2。系统使用 YOLOv8 分割模型检测羽毛球，估计三维位姿，驱动底盘导航至目标位置后触发机械臂完成拾取。

**Tested result / 测试效果：** Can pick up any non-overlapping shuttlecock, regardless of whether it is upright or lying on its side.
可以抓取任意不重叠的羽毛球，无论直立或侧卧。

---

## Prerequisites / 使用前提

> **Read this before using. / 使用前务必阅读。**

1. **Understand your ROS2 system first.** These scripts are standalone modules — you must integrate them into your own custom ROS2 package/node before running.
   **首先了解你的 ROS2 系统。** 这些脚本是独立模块，使用前需将代码集成到你自定义的 ROS2 package / node 中。

2. **Mechanical and systematic offsets exist.** Due to hardware tolerances and calibration differences between robots, detection results may vary. Tune the bias parameters (see below) to bring errors within an acceptable range.
   **存在系统性偏差和机械偏差。** 由于硬件公差和机器人个体差异，识别效果可能不完全一致，需要调整偏差参数进行调优，使误差在可接受范围内。

3. A trained YOLOv8 segmentation model (`best.pt`) is required. See the `training/` directory.
   需要训练好的 YOLOv8 分割模型权重 `best.pt`，参见 `training/` 目录。

---

## Files / 文件说明

| File | Description |
|---|---|
| `yolo8_detector.py` | **Core detection node.** YOLOv8 seg inference, publishes 2D/3D coordinates, posture (upright/lying), tip & head estimation. |
| `navigation.py` | **Navigation node.** Subscribes to head pose in `base_link`, drives the chassis to align with the target via closed-loop control. |
| `pickup_by_xyz.py` | **Auto grasp node.** Full ROS2 node; subscribes to detection topics, integrates with navigation, and executes the arm grasp sequence. |
| `grasp_by_xyz_node.py` | **Manual grasp utility.** Standalone script; pass target XYZ via CLI to trigger a single grasp. Useful for calibration and testing. |
| `kinematic_demo_notimer.py` | Kinematics test script; go-to-target + return home, sequential blocking execution (no timer). |
| `shuttlecock_axis.py` | Utility: estimates cylinder axis from point cloud (used for 3D orientation). |
| `onnx_pose_cam_gpu.py` | Standalone ONNX inference script (GPU); runs without ROS2, useful for offline testing. |
| `gpio_test.py` | GPIO / PWM test script for Jetson. |

---

## ROS2 Topics / 话题列表

### Published by `yolo8_detector.py`

| Topic | Type | Description |
|---|---|---|
| `/shuttlecock/mask` | `sensor_msgs/Image` | Binary segmentation mask |
| `/shuttlecock/detections` | `vision_msgs/Detection2DArray` | Bounding boxes |
| `/shuttlecock/uv_centroid` | `geometry_msgs/PointStamped` | Pixel centroid (u, v) |
| `/shuttlecock/head_pose_target` | `geometry_msgs/PoseStamped` | Head 3D position in `base_link` |
| `/shuttlecock/posture` | `std_msgs/String` | `"upright"` or `"lying"` |
| `/shuttlecock/z_span` | `std_msgs/Float32` | z-axis span of contour vertices |

### Subscribed by `navigation.py`

| Topic | Type | Description |
|---|---|---|
| `/shuttlecock/head_pose_target` | `geometry_msgs/PoseStamped` | Target head position |
| `/grasp_from_detector/state` | `std_msgs/String` | Grasp interlock state |

### Published by `navigation.py`

| Topic | Type | Description |
|---|---|---|
| `/cmd_vel` | `geometry_msgs/Twist` | Chassis velocity command |
| `~/state` | `std_msgs/String` | Navigator state (`done`, etc.) |

---

## Key Tuning Parameters / 关键调优参数

These parameters compensate for mechanical and systematic offsets. Adjust them for your specific robot.
以下参数用于补偿机械偏差和系统偏差，根据实际机器人进行调优。

### `yolo8_detector.py`

| Parameter | Default | Description |
|---|---|---|
| `conf_threshold` | `0.8` | Detection confidence threshold / 检测置信度阈值 |
| `upright_z_threshold` | — | z_span threshold to classify upright vs lying / 判断直立/侧卧的z跨度阈值 |
| `target_frame` | `base_link` | TF target frame / 目标坐标系 |
| `tip_interior_ratio` | `0.9` | Interior point ratio for lying tip selection / 侧卧时球尖内插比例 |

### `navigation.py`

| Parameter | Default | Description |
|---|---|---|
| `y_target` | `-0.025` | Target lateral offset (mechanical bias compensation) / 目标横向偏移（补偿机械偏差）|
| `y_band` | `0.3` | Lateral alignment tolerance / 横向对准容差 |
| `x_min` / `x_max` | `0.30 / 0.33` | Target distance window / 目标距离窗口 |
| `v_max` | `0.22` | Max forward speed (m/s) / 最大前进速度 |
| `w_max` | `1.2` | Max angular speed (rad/s) / 最大角速度 |

### `pickup_by_xyz.py`

| Parameter | Default | Description |
|---|---|---|
| `PICK_PITCH_DEG` | `85` | Arm pitch angle during grasp / 抓取时机械臂俯仰角 |
| `GRIPPER_CLOSE_PULSE` | `750` | Gripper close pulse width / 夹爪闭合脉宽 |
| `HOME_PULSES` | see file | Home position pulse widths per joint / 各关节归位脉宽 |

---

## Quick Start / 快速启动

```bash
# 1. Launch your robot base and camera nodes first
#    先启动底盘和相机节点

# 2. Run the detector node
ros2 run <your_package> yolo8_detector --ros-args \
  -p weight_path:=/path/to/best.pt \
  -p device:=0 \
  -p conf_threshold:=0.8

# 3. Run the navigation node
ros2 run <your_package> navigation

# 4. Run the auto pickup node
ros2 run <your_package> pickup_by_xyz

# Or trigger a single manual grasp (testing/calibration)
# 或手动触发单次抓取（用于测试/标定）
python grasp_by_xyz_node.py 0.29 0.0 0.08
python grasp_by_xyz_node.py 0.29 0.0 0.08 --no-home
```

---

## Notes / 注意事项

- This system is developed and tested on **NVIDIA Jetson** with a **depth RGB-D camera** and a **servo-driven robotic arm**.
  本系统在 **NVIDIA Jetson** 平台上开发，配合 **RGB-D 深度相机** 和 **舵机机械臂** 测试。
- TF2 must be running with a valid `camera_frame → base_link` transform.
  需要 TF2 正常运行，且存在 `camera_frame → base_link` 的坐标变换。
- If TF is unavailable, set the `fallback_extrinsic` 4×4 matrix in `yolo8_detector.py` as a fallback.
  若 TF 不可用，可在 `yolo8_detector.py` 中设置 `fallback_extrinsic` 外参矩阵兜底。
