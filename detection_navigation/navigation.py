#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import time
import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped, Twist
from std_srvs.srv import SetBool
from std_msgs.msg import String

def clamp(v, lo, hi): return lo if v < lo else hi if v > hi else v

class HeadChaseNavigator(Node):
    """
    订阅 HEAD(base_link) 控制底盘：
      - |y - y_target| > y_band 只转向；|y - y_target| ≤ y_band 才允许前后
      - 让 x 落在 [x_min, x_max] 窗口
      - 速度刹车限速 + 斜率限幅 抑制惯性
    与抓取互锁：
      - 订阅 /grasp_from_detector/state；若抓取“进行中”，强制停车并持续发布 state=done
    """

    def __init__(self):
        super().__init__('head_chase_navigator')

        # ===== 参数 =====
        self.declare_parameter('head_topic', '/shuttlecock/head_pose_target')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('control_rate_hz', 20.0)

        self.declare_parameter('y_band', 0.3)
        self.declare_parameter('y_target', -0.025)   # ⭐ 新增：目标Y对准位置（默认 -0.025）
        self.declare_parameter('x_min', 0.30)
        self.declare_parameter('x_max', 0.33)
        self.declare_parameter('x_target', 0.30)

        self.declare_parameter('v_max', 0.22)
        self.declare_parameter('v_back_max', 0.12)
        self.declare_parameter('w_max', 1.2)
        self.declare_parameter('k_y', 2.5)
        self.declare_parameter('k_x', 1.6)
        self.declare_parameter('a_brake', 0.1)
        self.declare_parameter('a_limit_up', 0.60)
        self.declare_parameter('a_limit_down', 0.80)

        self.declare_parameter('stale_timeout', 0.6)
        self.declare_parameter('auto_start', True)

        # 订阅抓取状态（互锁）
        self.declare_parameter('pickup_state_topic', '/grasp_from_detector/state')

        # ===== 读参数 =====
        self.head_topic = self.get_parameter('head_topic').value
        self.cmd_vel_topic = self.get_parameter('cmd_vel_topic').value
        self.rate_hz = float(self.get_parameter('control_rate_hz').value)

        self.y_band = float(self.get_parameter('y_band').value)
        self.y_target = float(self.get_parameter('y_target').value)  # ⭐ 读取 y_target
        self.x_min  = float(self.get_parameter('x_min').value)
        self.x_max  = float(self.get_parameter('x_max').value)
        self.x_target = float(self.get_parameter('x_target').value)

        self.v_max = float(self.get_parameter('v_max').value)
        self.v_back_max = float(self.get_parameter('v_back_max').value)
        self.w_max = float(self.get_parameter('w_max').value)
        self.k_y = float(self.get_parameter('k_y').value)
        self.k_x = float(self.get_parameter('k_x').value)

        self.a_brake = float(self.get_parameter('a_brake').value)
        self.a_limit_up = float(self.get_parameter('a_limit_up').value)
        self.a_limit_down = float(self.get_parameter('a_limit_down').value)

        self.stale_timeout = float(self.get_parameter('stale_timeout').value)
        self.enabled = bool(self.get_parameter('auto_start').value)

        self.pickup_state_topic = str(self.get_parameter('pickup_state_topic').value)

        # ===== 通信 =====
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        self.create_subscription(PoseStamped, self.head_topic, self._on_head, sensor_qos)
        self.pub_cmd = self.create_publisher(Twist, self.cmd_vel_topic, 10)
        self.pub_state = self.create_publisher(String, '~/state', 10)

        self.srv_enable = self.create_service(SetBool, '~/enable', self._on_enable)

        # 互锁：订阅抓取状态
        self._pickup_busy = False
        self.create_subscription(String, self.pickup_state_topic, self._on_pickup_state, 10)

        # 状态
        self.last_head = None  # (x,y,t)
        self.done = False
        self._v_prev = 0.0

        dt = 1.0 / max(1.0, self.rate_hz)
        self._dt = dt
        self.timer = self.create_timer(dt, self._loop)

        self.get_logger().info(
            f'✅ head_chase_navigator: rate={self.rate_hz}Hz, y_target={self.y_target:.3f}, '
            f'y_band=±{self.y_band:.2f}, x∈[{self.x_min:.2f},{self.x_max:.2f}]'
        )

    # ===== 回调 =====
    def _on_head(self, msg: PoseStamped):
        x = float(msg.pose.position.x); y = float(msg.pose.position.y)
        t = self.get_clock().now().nanoseconds * 1e-9
        self.last_head = (x, y, t)
        # 可选日志：self.get_logger().info(f'HEAD base_link: x={x:.3f}, y={y:.3f}')

    def _on_enable(self, req: SetBool.Request, resp: SetBool.Response):
        self.enabled = bool(req.data)
        if not self.enabled:
            self._stop(); self.done = False; self._v_prev = 0.0
        resp.success = True
        resp.message = f'enabled={self.enabled}'
        return resp

    def _on_pickup_state(self, msg: String):
        s = (msg.data or '').strip().lower()
        # 只要不是 'done' 或 'failed'，视为正在夹取/占用 → 导航停车
        self._pickup_busy = (s not in ('done', 'failed'))

    # ===== 循环 =====
    def _loop(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if not self.enabled:
            return

        # 🔒 抓取进行中 → 强制停车，并持续发布 done（给 pickup 作为“已停车”条件）
        if self._pickup_busy:
            self._apply_cmd(0.0, 0.0)
            if not self.done:
                self._v_prev = 0.0
                self._pub_state('done')
                self.get_logger().info('✅ 达到目标窗口，已停车（因抓取占用）')
                self.done = True
            return

        if self.last_head is None:
            self._apply_cmd(0.0, 0.0)
            return

        x, y, t = self.last_head
        if now - t > self.stale_timeout:
            self._apply_cmd(0.0, 0.0)
            return

        # 终止条件：x∈[x_min,x_max] 且 |y - y_target| ≤ y_band
        if (self.x_min <= x <= self.x_max) and (abs(y - self.y_target) <= self.y_band):
            if not self.done:
                self._apply_cmd(0.0, 0.0)
                self.done = True
                self._v_prev = 0.0
                time.sleep(1.8)
                self._pub_state('done')
                self.get_logger().info(
                    f'✅ 达到目标窗口，已停车（y≈{self.y_target:+.3f}，容差±{self.y_band:.3f}）'
                )
            return
        else:
            self.done = False

        # 角速度（围绕 y_target 居中）
        y_err = y - self.y_target
        w = clamp(self.k_y * y_err, -self.w_max, self.w_max)

        # 纵向速度（含刹车距离限速）
        if abs(y_err) > self.y_band:
            v_target = 0.0
        else:
            if x > self.x_max:
                v_raw = clamp(self.k_x * (x - self.x_target), 0.0, self.v_max)
                d_to_boundary = max(x - self.x_max, 0.0)
                v_allow = math.sqrt(max(0.0, 2.0 * self.a_brake * d_to_boundary))
                v_target = min(v_raw, self.v_max, v_allow)
            elif x < self.x_min:
                v_raw_mag = clamp(self.k_x * (self.x_target - x), 0.0, self.v_back_max)
                d_to_boundary = max(self.x_min - x, 0.0)
                v_allow_mag = math.sqrt(max(0.0, 2.0 * self.a_brake * d_to_boundary))
                v_target = -min(v_raw_mag, self.v_back_max, v_allow_mag)
            else:
                v_target = 0.0

        # 斜率限幅
        dt = self._dt
        if v_target > self._v_prev:
            v_cmd = min(v_target, self._v_prev + self.a_limit_up * dt)
        else:
            v_cmd = max(v_target, self._v_prev - self.a_limit_down * dt)
        self._v_prev = v_cmd

        self._apply_cmd(v_cmd, w)

    # ===== 工具 =====
    def _apply_cmd(self, v: float, w: float):
        tw = Twist(); tw.linear.x = float(v); tw.angular.z = float(w)
        self.pub_cmd.publish(tw)

    def _stop(self):
        self._apply_cmd(0.0, 0.0)

    def _pub_state(self, s: str):
        msg = String(); msg.data = s
        self.pub_state.publish(msg)


def main():
    rclpy.init()
    node = HeadChaseNavigator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._stop()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
