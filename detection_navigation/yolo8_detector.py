#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于 YOLOv8 分割模型（Seg）的 ROS2 检测节点（重写增强版 + 姿态判断）
- 保留/兼容原有功能（坐标发布、球尖/球头估计、目标坐标系转换、详细日志等）
- 新增：
  1) 计算分割多边形顶点的三维坐标（相机系/目标系）
  2) 求顶点 z 坐标的最大差值 z_span
  3) 基于阈值判断羽毛球姿态：z_span > upright_z_threshold → 直立("upright")，否则侧躺("lying")
  4) 发布话题：/shuttlecock/posture (std_msgs/String) 与 /shuttlecock/z_span (std_msgs/Float32)
"""

import os
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.time import Time
from sensor_msgs.msg import Image, CameraInfo
from vision_msgs.msg import (
    Detection2D, Detection2DArray,
    ObjectHypothesisWithPose, BoundingBox2D
)
from std_msgs.msg import Header, String, Float32
from geometry_msgs.msg import PointStamped, PolygonStamped, Point32, PoseStamped, Quaternion
from cv_bridge import CvBridge
import torch
import ultralytics
from ultralytics import YOLO

# === TF 相关 ===
import tf2_ros
import tf2_geometry_msgs


class ArmXYZ:
    """将相机坐标系下的 (x,y,z)/PoseStamped 转换到目标坐标系（target_frame），
    依赖调用方的 Node 提供 TF Buffer/Listener 运行环境。
    - 成功/失败均打印可读日志
    - 支持 4x4 外参兜底
    """
    def __init__(
        self,
        node: Node,
        target_frame: str = "base_link",
        tf_timeout_sec: float = 3.0,
        fallback_extrinsic: Optional[Tuple[Tuple[float, float, float, float],
                                           Tuple[float, float, float, float],
                                           Tuple[float, float, float, float],
                                           Tuple[float, float, float, float]]] = None,
    ):
        self.node = node
        self.target_frame = target_frame
        self.tf_timeout_sec = float(tf_timeout_sec)
        self.fallback_extrinsic = fallback_extrinsic

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, node)

    def transform_pose(self, pose_in: PoseStamped, target_frame: Optional[str] = None) -> Optional[PoseStamped]:
        tgt = target_frame or self.target_frame
        if pose_in.header.frame_id == tgt:
            self.node.get_logger().debug(f"TF: 输入已是目标坐标系 {tgt}")
            return pose_in
        try:
            if self.tf_buffer.can_transform(tgt, pose_in.header.frame_id, Time()):
                self.node.get_logger().debug(
                    f"TF: 尝试 {pose_in.header.frame_id} -> {tgt} (timeout={self.tf_timeout_sec}s)"
                )
                transform = self.tf_buffer.lookup_transform(
                    tgt, pose_in.header.frame_id, Time(), timeout=Duration(seconds=self.tf_timeout_sec)
                )
                pose_out = tf2_geometry_msgs.do_transform_pose_stamped(pose_in, transform)
                pose_out.header.frame_id = tgt
                pose_out.header.stamp = self.node.get_clock().now().to_msg()
                self.node.get_logger().info(
                    "TF: 转换成功 -> %s (x=%.3f, y=%.3f, z=%.3f)" % (
                        tgt,
                        pose_out.pose.position.x,
                        pose_out.pose.position.y,
                        pose_out.pose.position.z,
                    )
                )
                return pose_out
            else:
                self.node.get_logger().warn(
                    f"TF: 暂不可转换 {pose_in.header.frame_id} -> {tgt}，将尝试外参兜底(若设置)"
                )
        except Exception as e:
            self.node.get_logger().warn(f'TF转换异常 {pose_in.header.frame_id} -> {tgt}: {e}')
        return None

    def transform_xyz(self, xyz_cam: Tuple[float, float, float], source_frame: str) -> Optional[Tuple[float, float, float]]:
        pose_cam = PoseStamped()
        pose_cam.header.stamp = self.node.get_clock().now().to_msg()
        pose_cam.header.frame_id = source_frame
        pose_cam.pose.position.x = float(xyz_cam[0])
        pose_cam.pose.position.y = float(xyz_cam[1])
        pose_cam.pose.position.z = float(xyz_cam[2])
        pose_cam.pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)

        pose_out = self.transform_pose(pose_cam)
        if pose_out is not None:
            return (
                float(pose_out.pose.position.x),
                float(pose_out.pose.position.y),
                float(pose_out.pose.position.z),
            )

        # 兜底：使用外参矩阵（如提供）
        if self.fallback_extrinsic is not None:
            try:
                T = np.array(self.fallback_extrinsic, dtype=float).reshape(4, 4)
                P_cam = np.array([xyz_cam[0], xyz_cam[1], xyz_cam[2], 1.0], dtype=float)
                P_arm = T @ P_cam
                self.node.get_logger().info(
                    "TF: 使用外参兜底 -> %s (x=%.3f, y=%.3f, z=%.3f)" % (
                        self.target_frame, P_arm[0], P_arm[1], P_arm[2]
                    )
                )
                return (float(P_arm[0]), float(P_arm[1]), float(P_arm[2]))
            except Exception as e:
                self.node.get_logger().error(f'Fallback 外参矩阵变换失败: {e}')
        return None


class DetectorNode(Node):
    def __init__(self):
        super().__init__('detector_node_yolov8_seg_coords_logged')

        # ---------- 参数 ----------
        self.declare_parameter('weight_path', '/home/ubuntu/ros2_ws/src/shuttlecock_pickup/shuttlecock_pickup/yolov8n-seg.pt')
        self.declare_parameter('device', '0')
        self.declare_parameter('img_size', 640)
        self.declare_parameter('conf_threshold', 0.8)
        self.declare_parameter('iou_threshold', 0.4)
        self.declare_parameter('image_topic', '/depth_cam/rgb/image_raw')
        self.declare_parameter('output_topic', '/shuttlecock/detections')
        self.declare_parameter('mask_topic', '/shuttlecock/mask')
        self.declare_parameter('enable_visualization', True)
        self.declare_parameter('verbose_logging', True)

        # 3D/话题参数
        self.declare_parameter('uv_centroid_topic', '/shuttlecock/uv_centroid')
        self.declare_parameter('polygon_topic', '/shuttlecock/polygon_uv')
        self.declare_parameter('pose3d_topic', '/shuttlecock/pose3d')
        self.declare_parameter('enable_pose3d', True)
        self.declare_parameter('depth_topic', '/depth_cam/depth/image_raw')
        # 使用“深度”的 camera_info（与 depth 对齐）
        self.declare_parameter('camera_info_topic', '/depth_cam/depth/camera_info')
        self.declare_parameter('depth_scale', 1000.0)  # 16UC1 毫米 -> 米
        self.declare_parameter('depth_window_radius', 5)
        self.declare_parameter('approx_epsilon_factor', 0.01)

        # 球尖/球头参数与话题
        self.declare_parameter('head_ratio', 0.45)
        self.declare_parameter('endpoint_window_ratio', 0.15)
        self.declare_parameter('uv_tip_topic', '/shuttlecock/uv_tip')
        self.declare_parameter('uv_head_topic', '/shuttlecock/uv_head')
        self.declare_parameter('tip_pose3d_topic', '/shuttlecock/tip_pose3d')
        self.declare_parameter('head_pose3d_topic', '/shuttlecock/head_pose3d')

        # 目标坐标系转换相关参数（默认 base_link）
        self.declare_parameter('target_frame', 'base_link')
        self.declare_parameter('tf_timeout', 3)  # 秒
        # 统一的目标系话题
        self.declare_parameter('centroid_pose_target_topic', '/shuttlecock/centroid_pose_target')
        self.declare_parameter('tip_pose_target_topic', '/shuttlecock/tip_pose_target')
        self.declare_parameter('head_pose_target_topic', '/shuttlecock/head_pose_target')

        # 可选：外参兜底（4x4，按行展开）
        self.declare_parameter('fallback_extrinsic', [])

        # === 新增：姿态判断相关参数与话题 ===
        self.declare_parameter('upright_z_threshold', 0.07)     # 阈值（米）
        self.declare_parameter('zspan_sample_step', 2)          # 顶点采样步长，降低计算量
        self.declare_parameter('posture_topic', '/shuttlecock/posture')
        self.declare_parameter('z_span_topic', '/shuttlecock/z_span')

        self.declare_parameter('tip_interior_ratio', 0.9)  # lying: 内点比例 r（P=(1-r)*tip+r*centroid）

        # ---------- 设备 ----------
        weight_path = self.get_parameter('weight_path').get_parameter_value().string_value
        if not os.path.isfile(weight_path):
            raise FileNotFoundError(f'weight_path 不存在: {weight_path}')

        dev_raw = self.get_parameter('device').get_parameter_value().string_value
        self.device = (f'cuda:{dev_raw}' if dev_raw.isdigit() else dev_raw) if torch.cuda.is_available() else 'cpu'
        if self.device == 'cpu' and dev_raw.isdigit():
            self.get_logger().warn('CUDA 不可用，已回退到 CPU')

        # ---------- 模型 ----------
        self.get_logger().info(f'Loading YOLOv8 Segment model {weight_path} on {self.device}')
        self.model = YOLO(weight_path, task='segment')
        try:
            self.model.to(self.device)
        except Exception:
            pass

        self.get_logger().info(f"Ultralytics ver = {ultralytics.__version__}")
        self.get_logger().info(f"Model task     = {self.model.task}")
        self.get_logger().info(f"Model names    = {self.model.names}")

        # ---------- 其它属性 ----------
        self.img_size = self.get_parameter('img_size').get_parameter_value().integer_value
        self.conf_th = self.get_parameter('conf_threshold').get_parameter_value().double_value
        self.iou_th = self.get_parameter('iou_threshold').get_parameter_value().double_value
        self.bridge = CvBridge()
        self.enable_viz = self.get_parameter('enable_visualization').get_parameter_value().bool_value
        self.verbose = self.get_parameter('verbose_logging').get_parameter_value().bool_value

        # 3D相关缓存
        self.enable_pose3d = self.get_parameter('enable_pose3d').get_parameter_value().bool_value
        self.depth_scale = float(self.get_parameter('depth_scale').get_parameter_value().double_value)
        self.depth_window_radius = int(self.get_parameter('depth_window_radius').get_parameter_value().integer_value)
        self.approx_epsilon_factor = float(self.get_parameter('approx_epsilon_factor').get_parameter_value().double_value)
        self.head_ratio = float(self.get_parameter('head_ratio').get_parameter_value().double_value)
        self.endpoint_window_ratio = float(self.get_parameter('endpoint_window_ratio').get_parameter_value().double_value)

        self.last_depth_image: Optional[np.ndarray] = None
        self.last_depth_encoding: Optional[str] = None
        self.K: Optional[Tuple[float, float, float, float]] = None  # fx, fy, cx, cy
        self.last_caminfo_header: Optional[Header] = None

        # ---------- ROS 通信 ----------
        img_topic = self.get_parameter('image_topic').get_parameter_value().string_value
        det_topic = self.get_parameter('output_topic').get_parameter_value().string_value
        mask_topic = self.get_parameter('mask_topic').get_parameter_value().string_value
        uv_centroid_topic = self.get_parameter('uv_centroid_topic').get_parameter_value().string_value
        polygon_topic = self.get_parameter('polygon_topic').get_parameter_value().string_value
        pose3d_topic = self.get_parameter('pose3d_topic').get_parameter_value().string_value
        depth_topic = self.get_parameter('depth_topic').get_parameter_value().string_value
        caminfo_topic = self.get_parameter('camera_info_topic').get_parameter_value().string_value

        uv_tip_topic = self.get_parameter('uv_tip_topic').get_parameter_value().string_value
        uv_head_topic = self.get_parameter('uv_head_topic').get_parameter_value().string_value
        tip_pose3d_topic = self.get_parameter('tip_pose3d_topic').get_parameter_value().string_value
        head_pose3d_topic = self.get_parameter('head_pose3d_topic').get_parameter_value().string_value

        target_frame = self.get_parameter('target_frame').get_parameter_value().string_value
        tf_timeout = float(self.get_parameter('tf_timeout').get_parameter_value().integer_value)
        centroid_pose_target_topic = self.get_parameter('centroid_pose_target_topic').get_parameter_value().string_value
        tip_pose_target_topic = self.get_parameter('tip_pose_target_topic').get_parameter_value().string_value
        head_pose_target_topic = self.get_parameter('head_pose_target_topic').get_parameter_value().string_value

        fallback_extrinsic_param = self.get_parameter('fallback_extrinsic').get_parameter_value().double_array_value
        fallback_extrinsic = None
        if len(fallback_extrinsic_param) == 16:
            fallback_extrinsic = tuple(tuple(fallback_extrinsic_param[i*4:(i+1)*4]) for i in range(4))
            self.get_logger().warn('已加载 fallback_extrinsic 外参兜底矩阵 (4x4)')

        self.subscription = self.create_subscription(Image, img_topic, self.image_callback, 10)
        self.detection_publisher = self.create_publisher(Detection2DArray, det_topic, 10)
        self.mask_publisher = self.create_publisher(Image, mask_topic, 10)
        self.uv_centroid_pub = self.create_publisher(PointStamped, uv_centroid_topic, 10)
        self.polygon_pub = self.create_publisher(PolygonStamped, polygon_topic, 10)
        self.pose3d_pub = self.create_publisher(PoseStamped, pose3d_topic, 10)

        self.uv_tip_pub = self.create_publisher(PointStamped, uv_tip_topic, 10)
        self.uv_head_pub = self.create_publisher(PointStamped, uv_head_topic, 10)
        self.tip_pose3d_pub = self.create_publisher(PoseStamped, tip_pose3d_topic, 10)
        self.head_pose3d_pub = self.create_publisher(PoseStamped, head_pose3d_topic, 10)

        # 统一：目标坐标系下的三类位姿发布器（默认 base_link）
        self.centroid_pose_target_pub = self.create_publisher(PoseStamped, centroid_pose_target_topic, 10)
        self.tip_pose_target_pub = self.create_publisher(PoseStamped, tip_pose_target_topic, 10)
        self.head_pose_target_pub = self.create_publisher(PoseStamped, head_pose_target_topic, 10)

        # 新增：姿态与 z_span 发布器
        self.posture_pub = self.create_publisher(String, self.get_parameter('posture_topic').get_parameter_value().string_value, 10)
        self.zspan_pub = self.create_publisher(Float32, self.get_parameter('z_span_topic').get_parameter_value().string_value, 10)

        if self.enable_pose3d:
            self.depth_sub = self.create_subscription(Image, depth_topic, self.depth_callback, 10)
            self.caminfo_sub = self.create_subscription(CameraInfo, caminfo_topic, self.caminfo_callback, 10)

        if self.enable_viz:
            self.get_logger().info('可视化已启用')
            cv2.namedWindow('Shuttlecock Segmentation', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('Shuttlecock Segmentation', 900, 700)

            # ---- 新增：鼠标坐标与 base_link XYZ 显示支持 ----
            self._mouse_uv = None            # (u, v)
            self._mouse_base_xyz = None      # (x, y, z) in target_frame
            try:
                cv2.setMouseCallback('Shuttlecock Segmentation', self._on_mouse)
            except Exception:
                pass

        # 初始化 TF 转换工具
        self.arm_tf = ArmXYZ(self, target_frame=target_frame, tf_timeout_sec=tf_timeout, fallback_extrinsic=fallback_extrinsic)

        self.get_logger().info('YOLOv8 分割检测节点（含坐标发布 + 球尖/球头估计 + 目标坐标转换 + 姿态判断 + 全链路日志）已初始化')

    # ---------------------------
    # 深度/相机内参回调
    # ---------------------------
    def depth_callback(self, msg: Image):
        try:
            depth_img = self.bridge.imgmsg_to_cv2(msg)
            self.last_depth_image = depth_img
            self.last_depth_encoding = msg.encoding
            if self.verbose:
                self.get_logger().debug(f'深度图更新 shape={depth_img.shape} encoding={msg.encoding}')
        except Exception as e:
            self.get_logger().warn(f'深度图转换失败: {e}')

    def caminfo_callback(self, msg: CameraInfo):
        try:
            fx = float(msg.k[0]); fy = float(msg.k[4]); cx = float(msg.k[2]); cy = float(msg.k[5])
            self.K = (fx, fy, cx, cy)
            self.last_caminfo_header = msg.header
            self.get_logger().info('CameraInfo 已更新: fx=%.2f fy=%.2f cx=%.2f cy=%.2f frame=%s' % (fx, fy, cx, cy, msg.header.frame_id))
        except Exception as e:
            self.get_logger().warn(f'CameraInfo 解析失败: {e}')

    # ---------------------------
    # 主回调：RGB图像
    # ---------------------------
    def image_callback(self, msg: Image):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'图像转换失败: {e}')
            return

        h, w = cv_image.shape[:2]
        if self.verbose:
            self.get_logger().debug(f'收到图像: {w}x{h}, frame={msg.header.frame_id}')

        try:
            results = self.model(cv_image, conf=self.conf_th, iou=self.iou_th, imgsz=self.img_size, verbose=False)
        except Exception as e:
            self.get_logger().error(f'模型推理失败: {e}')
            return

        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = msg.header.frame_id

        det_array = Detection2DArray(); det_array.header = header
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        viz = cv_image.copy() if self.enable_viz else None

        uv_centroid_to_publish: Optional[Tuple[float, float]] = None
        polygon_to_publish: Optional[np.ndarray] = None
        uv_tip_to_publish: Optional[Tuple[float, float]] = None
        uv_head_to_publish: Optional[Tuple[float, float]] = None

        # === 新增：记录每个目标的姿态（仅日志/覆盖发布，按最后一个目标为准） ===
        last_posture = None
        last_zspan = None

        num_dets = 0
        if len(results) > 0:
            result = results[0]
            boxes = result.boxes
            masks = result.masks

            if boxes is not None and len(boxes) > 0:
                polys = masks.xy if (masks is not None and hasattr(masks, 'xy')) else None

                for i in range(len(boxes)):
                    b = boxes[i]
                    conf = float(b.conf.item()) if hasattr(b, 'conf') else 0.0
                    if conf < self.conf_th:
                        continue
                    num_dets += 1

                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())

                    det = Detection2D(); det.header = header
                    det.bbox = BoundingBox2D()
                    det.bbox.center.position.x = float((x1 + x2) / 2)
                    det.bbox.center.position.y = float((y1 + y2) / 2)
                    det.bbox.size_x = float(x2 - x1)
                    det.bbox.size_y = float(y2 - y1)

                    hyp = ObjectHypothesisWithPose()
                    cls_id = int(b.cls.item()) if hasattr(b, 'cls') else 0
                    cls_name = self._class_name(cls_id)
                    hyp.hypothesis.class_id = cls_name
                    hyp.hypothesis.score = conf
                    det.results.append(hyp)
                    det_array.detections.append(det)

                    if polys is not None and i < len(polys):
                        try:
                            pts = polys[i]
                            if pts is not None and len(pts) > 2:
                                pts_i32 = np.array(pts, dtype=np.int32)
                                cv2.fillPoly(combined_mask, [pts_i32], 255, lineType=cv2.LINE_AA)

                                M = cv2.moments(pts_i32)
                                if M['m00'] > 1e-6:
                                    cx = float(M['m10'] / M['m00'])
                                    cy = float(M['m01'] / M['m00'])
                                    uv_centroid_to_publish = (cx, cy)

                                contour = pts_i32.reshape(-1, 1, 2)
                                peri = cv2.arcLength(contour, True)
                                eps = self.approx_epsilon_factor * peri
                                approx = cv2.approxPolyDP(contour, eps, True)
                                polygon_to_publish = approx.reshape(-1, 2)

                                if uv_centroid_to_publish is not None:
                                    tip_uv, head_uv, axis, _ = self._estimate_tip_and_head(
                                        pts_i32.reshape(-1, 2).astype(np.float32),
                                        uv_centroid_to_publish
                                    )
                                    uv_tip_to_publish = tip_uv
                                    uv_head_to_publish = head_uv

                                # === 新增：计算 z_span & 姿态 ===
                                if self.enable_pose3d:
                                    zspan_step = max(1, int(self.get_parameter('zspan_sample_step').get_parameter_value().integer_value))
                                    # 使用原始多边形顶点（浮点）以获得更密集的采样
                                    poly_uv = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
                                    poly3d, z_span = self.compute_poly3d_and_max_zdiff(
                                        polygon_uv=poly_uv,
                                        sample_step=zspan_step,
                                        to_target=True  # 在目标系（如 base_link）判断更直观
                                    )
                                    if z_span is not None:
                                        thr = float(self.get_parameter('upright_z_threshold').get_parameter_value().double_value)
                                        posture = "upright" if z_span > thr else "lying"
                                        last_posture, last_zspan = posture, z_span
                                        # 发布
                                        self.posture_pub.publish(String(data=posture))
                                        self.zspan_pub.publish(Float32(data=float(z_span)))
                                        # 日志
                                        self.get_logger().info(f'[姿态] z_span={z_span:.3f} m, thr={thr:.3f} -> {posture} (cls={cls_name}, conf={conf:.2f})')
                                        # lying：用 0.9 内点Z最小规则重选 tip/head
                                        if posture == "lying" and uv_centroid_to_publish is not None:
                                            _res = self._select_tip_by_interior_z(
                                                pts_i32.reshape(-1, 2).astype(np.float32),
                                                uv_centroid_to_publish,
                                                header
                                            )
                                            if _res is not None:
                                                _tip, _head = _res
                                                if _tip is not None:
                                                    uv_tip_to_publish = _tip
                                                if _head is not None:
                                                    uv_head_to_publish = _head


                                if self.enable_viz:
                                    overlay = viz.copy()
                                    cv2.fillPoly(overlay, [pts_i32], (0, 255, 0), lineType=cv2.LINE_AA)
                                    alpha = 0.35
                                    viz = cv2.addWeighted(overlay, alpha, viz, 1 - alpha, 0)
                                    cv2.polylines(viz, [pts_i32], isClosed=True, color=(0, 200, 0), thickness=2)
                        except Exception as e:
                            self.get_logger().warn(f'处理分割多边形失败: {e}')

                    if self.enable_viz:
                        label = f"{cls_name}: {conf:.2f}"
                        cv2.rectangle(viz, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(viz, label, (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        self.get_logger().info(f'推理解出目标数量: {num_dets}')
        self._publish_outputs(det_array, combined_mask, header, viz if self.enable_viz else cv_image, results)

        # 2D 发布 + 可视化标记
        if uv_centroid_to_publish is not None:
            u, v = uv_centroid_to_publish
            pt_msg = PointStamped(); pt_msg.header = header
            pt_msg.point.x = float(u); pt_msg.point.y = float(v); pt_msg.point.z = 0.0
            self.uv_centroid_pub.publish(pt_msg)
            if self.verbose:
                self.get_logger().info(f'UV 质心: ({u:.1f}, {v:.1f})')
            if self.enable_viz:
                cv2.circle(viz, (int(round(u)), int(round(v))), 5, (255, 0, 0), -1)
                cv2.putText(viz, f"C=({u:.1f},{v:.1f})", (int(u)+6, int(v)-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        if polygon_to_publish is not None and len(polygon_to_publish) >= 3:
            poly_msg = PolygonStamped(); poly_msg.header = header
            for (px, py) in polygon_to_publish:
                poly_msg.polygon.points.append(Point32(x=float(px), y=float(py), z=0.0))
            self.polygon_pub.publish(poly_msg)

        # 发布球尖/球头 2D/3D + base_link
        if uv_tip_to_publish is not None:
            tu, tv = uv_tip_to_publish
            tmsg = PointStamped(); tmsg.header = header
            tmsg.point.x = float(tu); tmsg.point.y = float(tv); tmsg.point.z = 0.0
            self.uv_tip_pub.publish(tmsg)
            if self.enable_viz:
                cv2.circle(viz, (int(round(tu)), int(round(tv))), 6, (255, 0, 255), -1)
                cv2.putText(viz, "TIP", (int(tu)+6, int(tv)-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
            if self.enable_pose3d:
                tip_xyz = self._uv_to_pose3d((tu, tv))
                if tip_xyz is not None:
                    cam_frame = self._cam_frame(header)
                    self._publish_pose3d_pair(tip_xyz, cam_frame, self.tip_pose3d_pub, self.tip_pose_target_pub, label='TIP')

        if uv_head_to_publish is not None:
            hu, hv = uv_head_to_publish
            hmsg = PointStamped(); hmsg.header = header
            hmsg.point.x = float(hu); hmsg.point.y = float(hv); hmsg.point.z = 0.0
            self.uv_head_pub.publish(hmsg)

            if self.enable_viz:
                cv2.circle(viz, (int(round(hu)), int(round(hv))), 6, (0, 255, 255), -1)
                cv2.putText(viz, "HEAD", (int(hu)+6, int(hv)-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                if uv_tip_to_publish is not None:
                    cv2.arrowedLine(viz,
                                    (int(round(uv_tip_to_publish[0])), int(round(uv_tip_to_publish[1]))),
                                    (int(round(hu)), int(round(hv))),
                                    (0, 255, 255), 2, tipLength=0.25)

            if self.enable_pose3d:
                head_xyz = self._uv_to_pose3d((hu, hv))
                if head_xyz is not None:
                    cam_frame = self._cam_frame(header)
                    self._publish_pose3d_pair(head_xyz, cam_frame, self.head_pose3d_pub, self.head_pose_target_pub, label='HEAD')

        # 质心 3D + base_link
        if self.enable_pose3d and uv_centroid_to_publish is not None:
            pose3d = self._uv_to_pose3d(uv_centroid_to_publish)
            if pose3d is not None:
                cam_frame = self._cam_frame(header)
                self._publish_pose3d_pair(pose3d, cam_frame, self.pose3d_pub, self.centroid_pose_target_pub, label='CENTROID')

        # === 新增：在可视化窗口叠加 z_span 与姿态（若有） ===
        if self.enable_viz and (last_posture is not None) and (viz is not None):
            try:
                text = f"Posture: {last_posture}"
                if last_zspan is not None:
                    text += f"  z_span={last_zspan:.3f} m"
                cv2.putText(viz, text, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow('Shuttlecock Segmentation', viz)
                cv2.waitKey(1)
            except Exception as e:
                self.get_logger().warn(f'可视化刷新失败: {e}')
        elif self.enable_viz:
            try:
                cv2.imshow('Shuttlecock Segmentation', viz)
                cv2.waitKey(1)
            except Exception as e:
                self.get_logger().warn(f'可视化刷新失败: {e}')

    # ---------------------------
    # 鼠标事件：根据窗口中的(u,v)显示 base_link 下的 (x,y,z)
    # ---------------------------
    def _on_mouse(self, event, x, y, flags, param):
        # 仅在移动时更新，减少计算量
        if event == cv2.EVENT_MOUSEMOVE:
            self._mouse_uv = (float(x), float(y))
            self._mouse_base_xyz = None  # 清空，等待计算

            # 缺少深度或内参时无法计算
            if self.last_depth_image is None or self.K is None:
                return

            # 用已有方法：像素 -> 相机系 XYZ
            try:
                xyz_cam = self._uv_to_pose3d(self._mouse_uv)
            except Exception:
                xyz_cam = None

            if xyz_cam is None:
                return

            # 相机坐标系名（与 3D 发布逻辑保持一致）
            try:
                cam_frame = self._cam_frame(self.last_caminfo_header if self.last_caminfo_header is not None else Header(frame_id=''))
            except Exception:
                cam_frame = ''

            # 相机系 -> 目标系（默认 base_link）；失败时保持为 None
            try:
                tgt_xyz = self.arm_tf.transform_xyz(xyz_cam, source_frame=cam_frame)
                if tgt_xyz is not None:
                    self._mouse_base_xyz = (float(tgt_xyz[0]), float(tgt_xyz[1]), float(tgt_xyz[2]))
            except Exception:
                pass

    # ---------------------------
    def _publish_pose3d_pair(self, xyz_cam: Tuple[float, float, float], cam_frame: str,
                              pub_cam: rclpy.node.Node, pub_target: rclpy.node.Node, label: str = '') -> None:
        # 1) 相机坐标系下
        pose_cam = PoseStamped()
        pose_cam.header = self.last_caminfo_header if self.last_caminfo_header is not None else Header(frame_id=cam_frame)
        pose_cam.header.stamp = self.get_clock().now().to_msg()
        pose_cam.pose.position.x, pose_cam.pose.position.y, pose_cam.pose.position.z = map(float, xyz_cam)
        pose_cam.pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
        pub_cam.publish(pose_cam)
        if self.verbose:
            self.get_logger().info(f'{label} 相机系: (x={xyz_cam[0]:.3f}, y={xyz_cam[1]:.3f}, z={xyz_cam[2]:.3f}) frame={pose_cam.header.frame_id}')

        # 2) 目标坐标系（默认 base_link）
        xyz_target = self.arm_tf.transform_xyz(xyz_cam, source_frame=pose_cam.header.frame_id)
        if xyz_target is not None:
            tgt_pose = PoseStamped()
            tgt_pose.header.stamp = self.get_clock().now().to_msg()
            tgt_pose.header.frame_id = self.arm_tf.target_frame
            tgt_pose.pose.position.x, tgt_pose.pose.position.y, tgt_pose.pose.position.z = xyz_target
            tgt_pose.pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
            pub_target.publish(tgt_pose)
            self.get_logger().info(f'{label} 目标系[{self.arm_tf.target_frame}]: (x={xyz_target[0]:.3f}, y={xyz_target[1]:.3f}, z={xyz_target[2]:.3f})')
        else:
            self.get_logger().warn(f'{label} 目标坐标系转换失败 (frame={pose_cam.header.frame_id} -> {self.arm_tf.target_frame})')

    # ---------------------------
    def _publish_outputs(self, det_array: Detection2DArray, mask: np.ndarray, header: Header, viz_img: np.ndarray, results) -> None:
        self.detection_publisher.publish(det_array)
        try:
            mask_msg = self.bridge.cv2_to_imgmsg(mask, encoding='mono8')
            mask_msg.header = header
            self.mask_publisher.publish(mask_msg)
        except Exception as e:
            self.get_logger().warn(f'发布 mask 失败: {e}')
        if self.enable_viz:
            try:
                try:
                    sp = results[0].speed if (results and len(results) > 0) else {}
                    fps = 1000.0 / max(1.0, float(sp.get('inference', 0.0))) if sp else 0.0
                    cv2.putText(viz_img, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                except Exception:
                    pass
                # ---- 新增：在窗口叠加鼠标 UV 与目标坐标系 XYZ 文本 ----
                try:
                    if hasattr(self, '_mouse_uv') and self._mouse_uv is not None:
                        u, v = self._mouse_uv
                        cv2.putText(viz_img, f"UV: ({u:.1f}, {v:.1f})",
                                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        if hasattr(self, 'arm_tf'):
                            tf_name = getattr(self.arm_tf, 'target_frame', 'target')
                        else:
                            tf_name = 'target'
                        if hasattr(self, '_mouse_base_xyz') and self._mouse_base_xyz is not None:
                            x, y, z = self._mouse_base_xyz
                            cv2.putText(viz_img, f"{tf_name}: (x={x:.3f}, y={y:.3f}, z={z:.3f})",
                                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        else:
                            cv2.putText(viz_img, f"{tf_name}: N/A",
                                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
                except Exception:
                    pass
                # ------------------------------------------------------
                cv2.imshow('Shuttlecock Segmentation', viz_img)
                cv2.waitKey(1)
            except Exception as e:
                self.get_logger().warn(f'可视化失败: {e}')

    # ---------------------------
    # 将 2D 多边形顶点UV坐标转换为3D坐标，并计算z轴的最大差值（单位：米）。
    def compute_poly3d_and_max_zdiff(
        self,
        polygon_uv: np.ndarray,
        sample_step: int = 1,
        to_target: bool = False,
    ) -> Tuple[Optional[np.ndarray], Optional[float]]:
        # 前置条件：需要深度与内参
        if self.last_depth_image is None or self.K is None:
            self.get_logger().warn("compute_poly3d_and_max_zdiff: 缺少深度或内参，无法计算。")
            return None, None
        if polygon_uv is None or len(polygon_uv) == 0:
            return None, None

        # 采样降频（可选）
        pts_uv = np.asarray(polygon_uv, dtype=np.float32)
        step = max(1, int(sample_step))
        if step > 1:
            pts_uv = pts_uv[::step]

        points_3d = []
        z_vals = []

        # 当前相机坐标系名（用于可选的目标系转换）
        cam_frame = self._cam_frame(self.last_caminfo_header if self.last_caminfo_header is not None else Header(frame_id=""))

        for (u, v) in pts_uv:
            xyz_cam = self._uv_to_pose3d((float(u), float(v)))  # 相机系下的 (X, Y, Z)
            if xyz_cam is None:
                continue

            if to_target:
                # 相机 -> 目标系（如 base_link）
                if not hasattr(self, "arm_tf") or self.arm_tf is None:
                    tgt_xyz = None
                else:
                    tgt_xyz = self.arm_tf.transform_xyz(xyz_cam, source_frame=cam_frame)
                if tgt_xyz is None:
                    # 该顶点转换失败，跳过
                    continue
                points_3d.append([float(tgt_xyz[0]), float(tgt_xyz[1]), float(tgt_xyz[2])])
                z_vals.append(float(tgt_xyz[2]))
            else:
                points_3d.append([float(xyz_cam[0]), float(xyz_cam[1]), float(xyz_cam[2])])
                z_vals.append(float(xyz_cam[2]))

        if len(z_vals) < 2:
            return (np.asarray(points_3d, dtype=np.float32) if points_3d else None), None

        z_vals = np.asarray(z_vals, dtype=np.float32)
        z_span = float(np.max(z_vals) - np.min(z_vals))
        return np.asarray(points_3d, dtype=np.float32), z_span

    # ---------------------------
    def _uv_to_pose3d(self, uv: Tuple[float, float]) -> Optional[Tuple[float, float, float]]:
        """将像素坐标(u,v)映射为3D (X,Y,Z)（相机坐标系），使用深度图 + 内参。"""
        if self.last_depth_image is None or self.K is None:
            if self.verbose:
                self.get_logger().debug('3D 重建缺少深度/内参，跳过')
            return None

        fx, fy, cx, cy = self.K
        u, v = uv
        depth = self._robust_depth_at(int(round(u)), int(round(v)))
        if depth is None or depth <= 0.0 or not np.isfinite(depth):
            if self.verbose:
                self.get_logger().debug('无效深度，跳过该点 3D 计算')
            return None

        Z = float(depth)
        X = (float(u) - cx) / fx * Z
        Y = (float(v) - cy) / fy * Z
        if self.verbose:
            self.get_logger().debug(f'像素({u:.1f},{v:.1f}) -> 相机系(X={X:.3f}, Y={Y:.3f}, Z={Z:.3f})')
        return (X, Y, Z)

    def _robust_depth_at(self, u: int, v: int) -> Optional[float]:
        """在 (u,v) 附近提取鲁棒深度（米）。"""
        if self.last_depth_image is None:
            return None
        R = max(1, self.depth_window_radius)
        H, W = self.last_depth_image.shape[:2]
        x0, x1 = max(0, u - R), min(W, u + R + 1)
        y0, y1 = max(0, v - R), min(H, v + R + 1)
        roi = self.last_depth_image[y0:y1, x0:x1]
        if roi.size == 0:
            return None

        if roi.dtype == np.uint16:
            roi_m = roi.astype(np.float32) / float(self.depth_scale)
        else:
            roi_m = roi.astype(np.float32)

        valid = np.isfinite(roi_m) & (roi_m > 0)
        if not np.any(valid):
            return None
        depth_val = float(np.median(roi_m[valid]))
        return depth_val if np.isfinite(depth_val) and depth_val > 0 else None

    # ---------------------------
    def _estimate_tip_and_head(self, contour_xy: np.ndarray, centroid_uv: Tuple[float, float]):
        debug = {}
        if contour_xy is None or len(contour_xy) < 3:
            return None, None, None, debug

        C = np.array(centroid_uv, dtype=np.float32).reshape(1, 2)
        X = contour_xy.astype(np.float32) - C
        try:
            cov = np.cov(X.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            idx = int(np.argmax(eigvals))
            v1 = eigvecs[:, idx].astype(np.float32)
            if np.linalg.norm(v1) < 1e-8:
                return None, None, None, debug
            v1 = v1 / np.linalg.norm(v1)
            v2 = np.array([-v1[1], v1[0]], dtype=np.float32)
        except Exception:
            return None, None, None, debug

        t = X @ v1
        s = np.abs(X @ v2)
        t_min, t_max = float(np.min(t)), float(np.max(t))
        span = max(1e-6, t_max - t_min)
        window = max(1.0, self.endpoint_window_ratio * span)

        left_mask = t <= (t_min + window)
        right_mask = t >= (t_max - window)
        left_width = float(np.median(s[left_mask])) if np.any(left_mask) else float('inf')
        right_width = float(np.median(s[right_mask])) if np.any(right_mask) else float('inf')
        tip_is_min = left_width < right_width

        tip_idx = int(np.argmin(t)) if tip_is_min else int(np.argmax(t))
        tip_uv = (float(C[0, 0] + X[tip_idx, 0]), float(C[0, 1] + X[tip_idx, 1]))
        r = float(np.clip(self.head_ratio, 0.0, 1.0))
        head_uv = (tip_uv[0] + r * (float(C[0, 0]) - tip_uv[0]),
                   tip_uv[1] + r * (float(C[0, 1]) - tip_uv[1]))
        debug.update(dict(t_min=t_min, t_max=t_max, span=span, window=window,
                          left_width=left_width, right_width=right_width,
                          tip_is_min=tip_is_min, head_ratio=r))
        if self.verbose:
            self.get_logger().debug(f'端点估计: tip_is_min={tip_is_min}, head_ratio={r:.2f}')
        return tip_uv, head_uv, v1, debug
    
    #根据tip和质心0.9内插点处的z值选择tip
    def _select_tip_by_interior_z(self,
                                  contour_xy: np.ndarray,
                                  centroid_uv: Tuple[float, float],
                                  header: Header) -> Tuple[Optional[Tuple[float, float]],
                                                           Optional[Tuple[float, float]]]:
        """
        候选 tip：主轴两端、次轴两端、离质心最远点；对每个候选 tip 与质心连线取内点
        P=(1-r)*tip + r*centroid（r=tip_interior_ratio，默认0.9），
        在该内点处取鲁棒深度 -> 相机系XYZ -> TF到目标系取Z，Z最小者作为tip。
        返回：(tip_uv, head_uv)；若失败返回 (None, None)。
        """
        # 前置
        if contour_xy is None or len(contour_xy) < 3 or centroid_uv is None:
            return None, None
        if self.K is None or self.last_depth_image is None:
            return None, None

        # PCA 求主轴/次轴
        C = np.array(centroid_uv, dtype=np.float32).reshape(1, 2)
        X = contour_xy.astype(np.float32) - C
        try:
            cov = np.cov(X.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            v1 = eigvecs[:, int(np.argmax(eigvals))].astype(np.float32)
            n = float(np.linalg.norm(v1))
            if n < 1e-8:
                return None, None
            v1 /= n
            v2 = np.array([-v1[1], v1[0]], dtype=np.float32)
        except Exception:
            return None, None

        # 候选 tip（主轴两端、次轴两端、最远点），像素级去重
        t1, t2 = X @ v1, X @ v2
        idxs = {int(np.argmin(t1)), int(np.argmax(t1)), int(np.argmin(t2)), int(np.argmax(t2))}
        r2 = np.sum(X**2, axis=1)
        idxs.add(int(np.argmax(r2)))
        candidates = []
        seen = set()
        for k in idxs:
            uv = (float(C[0,0] + X[k,0]), float(C[0,1] + X[k,1]))
            key = (int(round(uv[0])), int(round(uv[1])))
            if key not in seen:
                seen.add(key)
                candidates.append(uv)
        if not candidates:
            return None, None

        # 参数 r
        try:
            r = float(np.clip(self.get_parameter('tip_interior_ratio').get_parameter_value().double_value, 0.0, 1.0))
        except Exception:
            r = 0.9

        # 在每个候选 tip 的内点处，计算目标系Z
        fx, fy, cx, cy = self.K
        best = None
        for tip in candidates:
            iu = (1.0 - r) * tip[0] + r * centroid_uv[0]
            iv = (1.0 - r) * tip[1] + r * centroid_uv[1]

            depth = self._robust_depth_at(int(round(iu)), int(round(iv)))
            if depth is None or depth <= 0:
                continue

            Z = float(depth)
            Xc = (float(iu) - cx) / fx * Z
            Yc = (float(iv) - cy) / fy * Z
            cam_frame = self._cam_frame(header)

            try:
                tgt = self.arm_tf.transform_xyz((Xc, Yc, Z), source_frame=cam_frame)
            except Exception:
                tgt = None
            if tgt is None:
                continue

            z_tgt = float(tgt[2])
            if (best is None) or (z_tgt < best[0]):
                best = (z_tgt, tip)

        if best is None:
            return None, None

        tip_uv = best[1]
        # head = tip→质心方向按 head_ratio 内插
        hr = float(np.clip(self.head_ratio, 0.0, 1.0))
        head_uv = (tip_uv[0] + hr * (centroid_uv[0] - tip_uv[0]),
                   tip_uv[1] + hr * (centroid_uv[1] - tip_uv[1]))

        if self.verbose:
            self.get_logger().info(f"[lying选择] r={r:.2f} 内点Z最小：tip={tip_uv}, Z={best[0]:.3f}")
        return tip_uv, head_uv
    

    def _class_name(self, cls_id: int) -> str:
        try:
            names = self.model.names
            if isinstance(names, dict):
                return str(names.get(cls_id, cls_id))
            if isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
                return str(names[cls_id])
        except Exception:
            pass
        return str(cls_id)

    def _cam_frame(self, header: Header) -> str:
        return self.last_caminfo_header.frame_id if self.last_caminfo_header is not None else header.frame_id

    def __del__(self):
        try:
            if getattr(self, 'enable_viz', False):
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass
        except Exception:
            pass


def main(args: Optional[list] = None):
    rclpy.init(args=args)
    node = DetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if getattr(node, 'enable_viz', False):
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
