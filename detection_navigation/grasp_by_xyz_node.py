#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于 grasp_by_xyz_node 的结构，新增命令行参数以控制“回家/松开”：
- 默认行为：**回家 + 松开**（与原流程一致）
- 可选参数：
  --no-home  -> 跳过回家（保持当前位置）
  --no-open  -> 跳过松开（保持夹持）

示例：
  python grasp_by_xyz_node.py 0.29 0 0.08            # 默认：回家+松开
  python grasp_by_xyz_node.py 0.29 0 0.08 --no-home  # 不回家，在原地松开
  python grasp_by_xyz_node.py 0.29 0 0.08 --no-open  # 回家但不松开
  python grasp_by_xyz_node.py 0.29 0 0.08 --no-home --no-open

说明：
- 仍保留 grasp 的整体流程、话题与脉宽配置；仅在末尾“回家/松开”两步按参数执行。
- XY 仍采用“直接使用输入坐标”的逻辑（不做径向偏移）。
"""

import sys
import math
import time
import argparse

import rclpy
from rclpy.node import Node

from servo_controller_msgs.msg import ServosPosition
from ros_robot_controller_msgs.msg import BuzzerState
from servo_controller.bus_servo_control import set_servo_position
from kinematics_msgs.srv import SetRobotPose

# ---------------- 常量（与原 grasp 保持一致） ----------------
PICK_PITCH_DEG = 85   # 末端俯仰角 (deg)

# 夹爪脉宽（与现有系统一致）
GRIPPER_CLOSE_PULSE = 750
GRIPPER_HOLD_PULSE  = 680
GRIPPER_OPEN_PULSE  = 200

# 回位安全姿态（默认脉宽回家，与项目保持一致）
HOME_PULSES = ((1, 500), (2, 720), (3, 100), (4, 120), (5, 500))
#mid--HOME_PULSES = ((1, 500), (2, 500), (3, 500), (4, 500), (5, 500))


def call_ik_and_move(node: Node, joints_pub, position, pitch_deg: float, move_duration: float = 1.5):
    """调用逆解服务，发布1~5关节脉宽（保持 grasp 的封装方式）"""
    client = node.create_client(SetRobotPose, '/kinematics/set_pose_target')
    node.get_logger().info('🔧 等待 /kinematics/set_pose_target ...')
    if not client.wait_for_service(timeout_sec=10.0):
        node.get_logger().error('❌ 逆解服务未就绪')
        return False

    req = SetRobotPose.Request()
    req.position = [float(position[0]), float(position[1]), float(position[2])]  # 直接使用输入 XY
    req.pitch = float(pitch_deg)
    req.pitch_range = [-180.0, 180.0]
    req.resolution = 1.0

    future = client.call_async(req)
    rclpy.spin_until_future_complete(node, future, timeout_sec=10.0)
    if not future.done():
        node.get_logger().error('❌ 逆解调用超时')
        return False

    resp = future.result()
    if not resp or not resp.success or not resp.pulse or len(resp.pulse) < 5:
        node.get_logger().error('❌ 逆解失败或脉宽返回异常')
        return False


    # 发布 1~5 关节脉宽
    print(resp.pulse)
    set_servo_position(
        joints_pub,
        move_duration,
        [(1, resp.pulse[0]),
         (2, resp.pulse[1]),
         (3, resp.pulse[2]),
         (4, resp.pulse[3]),
         (5, resp.pulse[4])]
    )
    return True


def beep(node: Node, buzzer_pub, freq=1900, on_time=0.2, off_time=0.01, repeat=1):
    """蜂鸣器提示"""
    try:
        msg = BuzzerState()
        msg.freq = int(freq)
        msg.on_time = float(on_time)
        msg.off_time = float(off_time)
        msg.repeat = int(repeat)
        buzzer_pub.publish(msg)
    except Exception as e:
        node.get_logger().warn(f'蜂鸣器发送失败: {e}')


def main():
    parser = argparse.ArgumentParser(description='Grasp by XYZ with optional home/open steps')
    parser.add_argument('x', type=float, help='target x in base_link [m]')
    parser.add_argument('y', type=float, help='target y in base_link [m]')
    parser.add_argument('z', type=float, help='target z in base_link [m]')
    # 新增可选参数：默认执行，使用 --no-* 来跳过
    parser.add_argument('--no-home', action='store_true', help='跳过回家（默认回家）')
    parser.add_argument('--no-open', action='store_true', help='跳过松开（默认松开）')
    args = parser.parse_args()

    x0, y0, z0 = args.x, args.y, args.z
    do_home = not args.no_home
    do_open = not args.no_open

    # 基本有效性检查
    if any(math.isnan(v) or math.isinf(v) for v in (x0, y0, z0)):
        print('参数无效：包含 NaN/Inf')
        sys.exit(1)

    rclpy.init()
    node = rclpy.create_node('grasp_by_xyz_cli')

    # 发布器（保持 grasp 的话题与行为）
    joints_pub = node.create_publisher(ServosPosition, '/servo_controller', 1)
    buzzer_pub = node.create_publisher(BuzzerState, '/ros_robot_controller/set_buzzer', 1)

    # 直接使用输入坐标
    target_pose = [x0, y0, z0]
    pitch_angle = PICK_PITCH_DEG

    node.get_logger().info(
        f"🎯 输入点: ({x0:.3f}, {y0:.3f}, {z0:.3f}) → 目标: ({target_pose[0]:.3f}, {target_pose[1]:.3f}, {target_pose[2]:.3f}), pitch={pitch_angle}°")

    # 蜂鸣器提示开始
    beep(node, buzzer_pub, 1900, 0.2)

    # 调用逆解 & 运动
    ok = call_ik_and_move(node, joints_pub, target_pose, pitch_angle, move_duration=1.5)
    print(joints_pub)
    if not ok:
        node.get_logger().error('❌ 运动失败，退出')
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(2)

    # 等待到位
    time.sleep(1.0)

    # 闭合夹爪（保持原 grasp 时序与脉宽）
    set_servo_position(joints_pub, 0.8, ((10, GRIPPER_CLOSE_PULSE),))
    time.sleep(1.0)

    # 回家（可选，默认执行）
    if do_home:
        node.get_logger().info('🏠 回家（保持夹爪握持）')
        set_servo_position(joints_pub, 1.3, (*HOME_PULSES, (10, GRIPPER_HOLD_PULSE)))
        time.sleep(2.2)
    else:
        node.get_logger().info('⏭️ 跳过回家（按参数 --no-home）')

    # 松爪（可选，默认执行）
    if do_open:
        node.get_logger().info('🔓 松开夹爪')
        set_servo_position(joints_pub, 0.8, ((10, GRIPPER_OPEN_PULSE),))
        time.sleep(0.8)
    else:
        node.get_logger().info('⏭️ 跳过松开（按参数 --no-open）')

    node.get_logger().info('✅ 拾取流程结束')
    beep(node, buzzer_pub, 1500, 0.15)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
