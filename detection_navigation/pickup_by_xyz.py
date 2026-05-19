#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import math
import threading
import argparse
from typing import Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from servo_controller_msgs.msg import ServosPosition
from ros_robot_controller_msgs.msg import BuzzerState
from kinematics_msgs.srv import SetRobotPose
from servo_controller.bus_servo_control import set_servo_position

import Jetson.GPIO as GPIO

# === 抓取动作常量（按需微调） ===
PICK_PITCH_DEG = 85
GRIPPER_CLOSE_PULSE = 750
GRIPPER_HOLD_PULSE  = 680
GRIPPER_OPEN_PULSE  = 200
HOME_PULSES = ((1, 500), (2, 720), (3, 100), (4, 120), (5, 500))  # 1..5 为关节，10 为夹爪
Target_PULSES = ((1, 500), (2, 439), (3, 460), (4, 424), (5, 500))

class GraspFromDetectorNode(Node):
    """
    posture-aware 版本：
      - upright：沿用你的原逻辑（只用位置 + 固定俯抓 pitch）
      - lying  ：保持俯抓，但在抓取前将关节5（腕部）朝向旋转到“垂直于 head→centroid 连线”
    其它逻辑（导航done联动、线性标定映射、抓取节拍）与原版保持一致。
    """

    def __init__(self,
                 target_type: str = "head",
                 period_sec: float = 4.0):
        super().__init__('grasp_from_detector_posture')

        # —— ROS 参数
        self.declare_parameter('nav_state_topic', '/head_chase_navigator/state')
        self.declare_parameter('require_nav_done', False)  # 置 False 可关闭与导航联动

        # === 线性映射系数（与你给的脚本一致，可按需从参数读取或硬编码标定值）
        # x_g = ax * x_cam + bx
        # y_g = ay * y_cam + by
        # z_g = p  * x_cam + q  * y_cam + r
        self._ax, self._bx = 1.160487045081111, -0.025730138340408607
        self._ay, self._by = 1.248774999252244,  0.023126826504705586
        # z_g = p  * x_cam + q  * y_cam + r
# 姿态相关的两套 z 轴标定：upright 与 lying 分别使用不同的 (p,q,r)
        self._z_coeffs_upright = (0.24098635337715912, -0.006321511592233146, -0.02262250175828433)  # 直立
        self._z_coeffs_lying   = (0.24098635337715912, -0.006321511592233146, -0.08462250175828433)  # 侧躺

        # 标定范围（用于 clamp）
        self._xcam_min, self._xcam_max = 0.246, 0.353
        self._ycam_min, self._ycam_max = -0.130, 0.075

        # === NEW: 姿态与腕部(yaw)参数 ===
        self.declare_parameter('posture_topic', '/shuttlecock/posture')
        self.declare_parameter('yaw_perp_offset_deg', 0.0)
        self.declare_parameter('jaw_axis_offset_deg', 90)   # “垂直于 head→centroid”的偏置（+90° 或 -90°）
        self.declare_parameter('yaw_pulse_gain', -4.1667)          # [pulse/deg] 线性映射斜率（需现场标定）
        self.declare_parameter('yaw_pulse_offset', 500.0)      # [pulse]     0° 时脉宽（需现场标定）
        self.declare_parameter('yaw_pulse_min', 0)           # 安全下限
        self.declare_parameter('yaw_pulse_max', 1000)           # 安全上限
        self.declare_parameter('yaw_settle_time', 0.8)        # 设定后等待稳定时间（秒）

        self.target_type = target_type
        self.period_sec = float(period_sec)

        # 发布器
        self.joints_pub = self.create_publisher(ServosPosition, '/servo_controller', 1)
        self.buzzer_pub = self.create_publisher(BuzzerState, '/ros_robot_controller/set_buzzer', 1)
        self.state_pub  = self.create_publisher(String, '~/state', 10)

        # 订阅 QoS
        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # 订阅 yolo8_detector 的 base_link 位姿
        self.last_tip:      Optional[Tuple[float, float, float, float]] = None
        self.last_head:     Optional[Tuple[float, float, float, float]] = None
        self.last_centroid: Optional[Tuple[float, float, float, float]] = None

        self.create_subscription(PoseStamped, '/shuttlecock/tip_pose_target',      self._on_tip,      qos_sensor)
        self.create_subscription(PoseStamped, '/shuttlecock/head_pose_target',     self._on_head,     qos_sensor)
        self.create_subscription(PoseStamped, '/shuttlecock/centroid_pose_target', self._on_centroid, qos_sensor)

        # 订阅姿态
        self.posture_topic = str(self.get_parameter('posture_topic').value)
        self.last_posture: str = "upright"
        self.create_subscription(String, self.posture_topic, self._on_posture, 10)

        # 订阅导航状态（可选）
        self.nav_state_topic = str(self.get_parameter('nav_state_topic').value)
        self.require_nav_done = bool(self.get_parameter('require_nav_done').value)
        self.last_nav_state: Optional[str] = None
        self.last_nav_state_time: float = 0.0
        self.create_subscription(String, self.nav_state_topic, self._on_nav_state, 10)

        # —— 调度：固定 10Hz tick，自管下一次触发时间
        self.busy = False
        self._fresh_limit = max(2.0, 0.9 * self.period_sec)  # “新鲜度窗口”
        self.next_fire_time = self.get_clock().now().nanoseconds * 1e-9  # 立刻可触发
        self._last_ages_print_time = 0.0
        self.tick_timer = self.create_timer(0.1, self._tick)  # 10Hz

        self.get_logger().info(
            f'✅ grasp_from_detector(posture-aware): target={self.target_type}, period={self.period_sec:.1f}s, '
            f'nav_state_topic={self.nav_state_topic} (linear map + wrist yaw for lying)'
        )

    # ====== 订阅：缓存最新坐标/姿态 ======
    def _on_tip(self, msg: PoseStamped):
        self.last_tip = (float(msg.pose.position.x), float(msg.pose.position.y), float(msg.pose.position.z),
                         float(self.get_clock().now().nanoseconds))
        self.get_logger().info(f'TIP base_link: x={self.last_tip[0]:.3f}, y={self.last_tip[1]:.3f}, z={self.last_tip[2]:.3f}')

    def _on_head(self, msg: PoseStamped):
        self.last_head = (float(msg.pose.position.x), float(msg.pose.position.y), float(msg.pose.position.z),
                          float(self.get_clock().now().nanoseconds))
        self.get_logger().info(f'HEAD base_link: x={self.last_head[0]:.3f}, y={self.last_head[1]:.3f}, z={self.last_head[2]:.3f}')

    def _on_centroid(self, msg: PoseStamped):
        self.last_centroid = (float(msg.pose.position.x), float(msg.pose.position.y), float(msg.pose.position.z),
                              float(self.get_clock().now().nanoseconds))
        self.get_logger().info(f'CENTROID base_link: x={self.last_centroid[0]:.3f}, y={self.last_centroid[1]:.3f}, z={self.last_centroid[2]:.3f}')

    def _on_posture(self, msg: String):
        if msg and msg.data:
            self.last_posture = msg.data.strip().lower()
            self.get_logger().info(f'[posture] {self.last_posture}')

    # ====== 订阅：导航状态 ======
    def _on_nav_state(self, msg: String):
        self.last_nav_state = (msg.data or '').strip().lower()
        self.last_nav_state_time = self.get_clock().now().nanoseconds * 1e-9

    # === 线性映射（沿用原脚本思路：head → grasp 坐标） ===
    def _head_to_grasp_linear(self, x_cam: float, y_cam: float, z_cam_unused: float) -> Tuple[float, float, float]:
        # clamp 到标定范围，避免外推导致发散
        xc = min(max(x_cam, self._xcam_min), self._xcam_max)
        yc = min(max(y_cam, self._ycam_min), self._ycam_max)

        xg = self._ax * xc + self._bx
        yg = self._ay * yc + self._by

        # === 根据姿态选择 z 的线性系数（upright / lying）===
        if self.last_posture == 'lying':
            pz, qz, rz = self._z_coeffs_lying
            posture_tag = "lying"
        else:
            pz, qz, rz = self._z_coeffs_upright
            posture_tag = "upright"

        zg = pz * xc + qz * yc + rz

        self.get_logger().info(
            f'📐 head→grasp map[{posture_tag}]: cam=({x_cam:.3f},{y_cam:.3f}) '
            f'→ clamped=({xc:.3f},{yc:.3f}) → grasp=({xg:.3f},{yg:.3f},{zg:.3f}); '
            f'z_coeffs=(p={pz:.6f}, q={qz:.6f}, r={rz:.6f})'
        )
        return xg, yg, zg


    # ====== 调度：到点且空闲 -> 触发一轮 ======
    def _tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9

        # 每 1s 打印一次“上一次消息年龄”，定位是否真有上游数据
        if now - self._last_ages_print_time >= 1.0:
            def age(tup): 
                return f"{(now - tup[3]*1e-9):.1f}s" if tup else "—"
            self.get_logger().info(f'⏲️ last ages: head={age(self.last_head)}, tip={age(self.last_tip)}, centroid={age(self.last_centroid)}, posture={self.last_posture}, nav_state={self.last_nav_state}')
            self._last_ages_print_time = now

        if self.busy or now < self.next_fire_time:
            return

        # ✅ 只有 navigation 报告 'done' 才能开始抓取（可选）
        if self.require_nav_done and (self.last_nav_state != 'done'):
            self.next_fire_time = now + 0.2
            return

        pose = self._pick_latest_pose(self.target_type)
        if pose is None:
            self.get_logger().warn('没有可用的目标坐标，跳过本轮')
            self.next_fire_time = now + self.period_sec
            self.get_logger().info(f'⏱️ 下一轮将在 {self.period_sec:.1f}s 后触发')
            return

        # 使用线性映射（head→grasp）或直接使用当前目标坐标
        if self.target_type == 'head':
            x, y, z = self._head_to_grasp_linear(pose[0], pose[1], pose[2])
        else:
            x, y, z = pose

        self.get_logger().info(f'🎯 本轮抓取目标(映射后): ({x:.3f}, {y:.3f}, {z:.3f}) — posture={self.last_posture}')

        # 进入 busy，开始一轮，并预先安排“下一次最早触发点”
        self.busy = True
        self.next_fire_time = now + self.period_sec
        self.get_logger().info(f'⏱️ 下一轮将在 {self.period_sec:.1f}s 后触发')

        threading.Thread(target=self._grasp_sequence, args=(x, y, z), daemon=True).start()

    def _pick_latest_pose(self, which: str) -> Optional[Tuple[float, float, float]]:
        now_ns = float(self.get_clock().now().nanoseconds)
        fresh_limit = self._fresh_limit

        def fresh(t_ns: float) -> bool:
            return (now_ns - t_ns) * 1e-9 <= fresh_limit

        cand = None
        if which == 'head' and self.last_head and fresh(self.last_head[3]):
            cand = self.last_head
        elif which == 'tip' and self.last_tip and fresh(self.last_tip[3]):
            cand = self.last_tip
        elif which == 'centroid' and self.last_centroid and fresh(self.last_centroid[3]):
            cand = self.last_centroid
        else:
            for p in [self.last_head, self.last_tip, self.last_centroid]:
                if p and fresh(p[3]):
                    cand = p
                    break
        return (cand[0], cand[1], cand[2]) if cand else None
    

    def inhalation(self):
        self.get_logger().info('吸气')
        GPIO.cleanup()
        # 使用物理引脚编号（BOARD）
        GPIO.setmode(GPIO.BOARD)
        pwm_pin = 15
        pwm_pin1=32
        GPIO.setup(pwm_pin, GPIO.OUT)
        GPIO.setup(pwm_pin1, GPIO.OUT)

        # pwm_pin = 16   # 举例，Jetson Nano 的 33 脚可配置为 PWM
        # GPIO.setup(pwm_pin, GPIO.OUT)

        # # 建立 PWM 对象，频率 1000Hz
        # pwm = GPIO.PWM(pwm_pin, 5)
        # pwm.start(100)
        # # pwm.ChangeDutyCycle(7)
        # time.sleep(1.5)
        # pwm.stop()
        GPIO.output(pwm_pin, GPIO.HIGH)   # 打开
        time.sleep(2.5)
        self.get_logger().info('到目标机械臂📡位置并🚀 发射')
        set_servo_position(self.joints_pub, 1.5, Target_PULSES)
        time.sleep(1.0)  # 等待到位
        GPIO.output(pwm_pin1, GPIO.HIGH)
        time.sleep(1.5)
        GPIO.output(pwm_pin1, GPIO.LOW)    # 关闭
        time.sleep(0.5)
        GPIO.output(pwm_pin, GPIO.LOW)
        time.sleep(1.0)
        GPIO.cleanup()

    # ====== 抓取流程（在线程里执行） ======
    def _grasp_sequence(self, x: float, y: float, z: float):
        self.get_logger().info('🟡 busy=True（开始抓取）')
        try:
            self._pub_state('starting')
            self._beep(1900, 0.2)

            # Step 0: 回家 + 张开
            self.get_logger().info('🏠 回家 + 🔓 张开夹爪')
            set_servo_position(self.joints_pub, 1.0, (*HOME_PULSES, (10, GRIPPER_OPEN_PULSE)))
            time.sleep(1.6)

            
            # Step 0.5: lying 先旋转腕部到垂直于 head→centroid，避免靠近目标后再旋转引起碰撞/位移
            wrist_override = None
            if self.last_posture == 'lying' and self.last_head and self.last_centroid:
                wrist_override = self._rotate_wrist_perpendicular_to_head_centroid()
                time.sleep(float(self.get_parameter('yaw_settle_time').value))
# Step 1: 逆解到目标（俯抓，统一使用固定 pitch）
            if not self._call_ik_and_move([x, y, z], PICK_PITCH_DEG, move_duration=1.5, wrist_pulse_override=wrist_override):
                self.get_logger().error('❌ 逆解/运动失败，放弃本轮')
                self._pub_state('failed')
                return
            time.sleep(1.8)

            # Step 2: 夹紧
            self.get_logger().info('✊ 夹紧')
            set_servo_position(self.joints_pub, 0.8, ((10, GRIPPER_CLOSE_PULSE),))
            time.sleep(1.0)
            # 进行吸气与发射
            self.inhalation()

            # Step 3: 回家（握持）
            self.get_logger().info('↩️ 回家（保持握持）')
            set_servo_position(self.joints_pub, 1.3, (*HOME_PULSES, (10, GRIPPER_HOLD_PULSE)))
            time.sleep(2.2)

            # Step 4: 松开
            self.get_logger().info('🔓 松开')
            set_servo_position(self.joints_pub, 0.8, ((10, GRIPPER_OPEN_PULSE),))
            time.sleep(0.8)

            self._beep(1500, 0.15)
            self._pub_state('done')
            self.get_logger().info('✅ 本轮抓取完成')
        finally:
            # 抓取完成后，从“完成时刻”再等 period 秒
            now = self.get_clock().now().nanoseconds * 1e-9
            self.next_fire_time = max(self.next_fire_time, now) + self.period_sec
            self.busy = False
            self.get_logger().info('🟢 busy=False（抓取结束）')
            self.get_logger().info(f'⏱️ 完成后重新计时，下一轮将在 {self.period_sec:.1f}s 后触发')

    # ====== wrist yaw：让关节5垂直于 head→centroid ======
    
    def _rotate_wrist_perpendicular_to_head_centroid(self) -> int:
        # ====== 读取与标定参数（用于角度->脉宽的线性映射） ======
        yaw_perp_offset_deg = float(self.get_parameter('yaw_perp_offset_deg').value)  # 全局微调（度）
        jaw_axis_offset_deg = float(self.get_parameter('jaw_axis_offset_deg').value)  # 机械零位偏置（度）
        yaw_gain   = float(self.get_parameter('yaw_pulse_gain').value)                # [pulse/deg]
        yaw_offset = float(self.get_parameter('yaw_pulse_offset').value)              # [pulse]
        yaw_min    = int(self.get_parameter('yaw_pulse_min').value)                   # 脉宽下限
        yaw_max    = int(self.get_parameter('yaw_pulse_max').value)                   # 脉宽上限

        # ====== 读取 head & centroid 最新坐标 ======
        hx, hy, _, _ = self.last_head
        cx, cy, _, _ = self.last_centroid

        # ====== 计算 head→centroid 的方向角（度） ======
        # 原始方向角：相对于 +X 轴（右手坐标），范围 (-180, 180]
        angle_line_orig = math.degrees(math.atan2(cy - hy, cx - hx))

        # 归一化：把 0° 与 180° 视为同一水平线（便于“y 相同→500 脉宽”的调试与判断）
        # 范围收敛到 [-90, 90]，这样左右水平都会归一到 0° 附近
        angle_line = ((angle_line_orig + 90.0) % 180.0) - 90.0  # -> [-90, 90]

        # ====== 让夹爪方向与连线垂直：先 +90°，再扣机械偏置，再加全局微调 ======
        desired_jaw = angle_line + 90.0
        base_yaw = desired_jaw - jaw_axis_offset_deg + yaw_perp_offset_deg

        # ====== 角度 -> 脉宽（线性映射），并做夹限 ======
        pulse_raw = int(round(yaw_gain * base_yaw + yaw_offset))  # 未夹限的计算值
        pulse = max(yaw_min, min(yaw_max, pulse_raw))             # 夹限后的安全值

        # ====== 下发仅关节5（腕部）的目标脉宽 ======
        set_servo_position(self.joints_pub, 0.5, ((5, pulse),))

        # ====== 调试日志：打印坐标、角度链路与脉宽 ======
        # self.get_logger().info(
        #     # 坐标与角度链路
        #     (
        #         "[wrist-debug] head=(%.3f, %.3f)  centroid=(%.3f, %.3f)  "
        #         "angle_line_orig=%.2f°  angle_line(norm)=%.2f°  "
        #         "desired_jaw=%.2f°  base_yaw=%.2f°  "
        #         # 脉宽与映射参数
        #         "pulse_raw=%d  pulse=%d  "
        #         "gain=%.4f  offset=%.1f  limits=[%d,%d]"
        #     ) % (hx, hy, cx, cy,
        #         angle_line_orig, angle_line,
        #         desired_jaw, base_yaw,
        #         pulse_raw, pulse,
        #         yaw_gain, yaw_offset, yaw_min, yaw_max)
        # )

        return pulse

    # ====== 逆解 & 运动（避免嵌套 spin） ======
    def _call_ik_and_move(self, position, pitch_deg: float = 85.0, move_duration: float = 1.5, wrist_pulse_override: int | None = None) -> bool:
        client = self.create_client(SetRobotPose, '/kinematics/set_pose_target')
        self.get_logger().info('🔧 等待 /kinematics/set_pose_target ...')
        if not client.wait_for_service(timeout_sec=10.0):
            self.get_logger().error('❌ 逆解服务未就绪')
            return False

        req = SetRobotPose.Request()
        req.position = [float(position[0]), float(position[1]), float(position[2])]
        req.pitch = float(pitch_deg)
        req.pitch_range = [-180.0, 180.0]
        req.resolution = 1.0

        future = client.call_async(req)

        t0 = time.time()
        while rclpy.ok() and (time.time() - t0) < 10.0 and not future.done():
            time.sleep(0.01)

        if not future.done():
            self.get_logger().error('❌ 逆解调用超时')
            return False

        resp = future.result()
        if not resp or not resp.success or not resp.pulse or len(resp.pulse) < 5:
            self.get_logger().error('❌ 逆解失败或脉宽返回异常')
            return False

        # 保持预旋腕部角度，不让IK覆盖
        if wrist_pulse_override is not None:
            resp.pulse[4] = int(wrist_pulse_override)

        set_servo_position(
            self.joints_pub, move_duration,
            [(1, resp.pulse[0]), (2, resp.pulse[1]), (3, resp.pulse[2]), (4, resp.pulse[3]), (5, resp.pulse[4])]
        )
        return True

    # ====== 小工具 ======
    def _beep(self, freq=1900, on_time=0.2, off_time=0.01, repeat=1):
        try:
            msg = BuzzerState()
            msg.freq = int(freq); msg.on_time = float(on_time); msg.off_time = float(off_time); msg.repeat = int(repeat)
            self.buzzer_pub.publish(msg)
        except Exception as e:
            self.get_logger().warn(f'蜂鸣器发送失败: {e}')

    def _pub_state(self, s: str):
        msg = String(); msg.data = s
        self.state_pub.publish(msg)


def main():
    parser = argparse.ArgumentParser(description='定时从 YOLO 目标系(base_link)坐标抓取（posture-aware）')
    parser.add_argument('--target', choices=['tip', 'head', 'centroid'], default='head')
    parser.add_argument('--period', type=float, default=4.0)
    args = parser.parse_args()

    rclpy.init()
    node = GraspFromDetectorNode(
        target_type=args.target,
        period_sec=args.period
    )

    from rclpy.executors import MultiThreadedExecutor
    executor = MultiThreadedExecutor(num_threads=2)
    try:
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
