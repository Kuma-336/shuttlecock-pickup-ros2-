#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from rclpy.task import Future
from kinematics_msgs.srv import SetRobotPose
from servo_controller.bus_servo_control import set_servo_position
from servo_controller_msgs.msg import ServosPosition
import argparse
import time

class GoToAndHome(Node):
    """
    Demo（无定时器版）: 到 base_link 目标点 -> 进给(伸长) -> 夹爪收紧到最小值 -> 回默认位置（支持 IK 回家/脉宽回家两种模式，默认 IK）
    - 位姿运动：/kinematics/set_pose_target (SetRobotPose)
    - 回位：发布舵机脉宽到 /servo_controller
    - 夹爪：通道10，脉宽可配

    改动点：去掉 create_timer / 回调式链路，改为顺序阻塞执行（spin_until_future_complete + time.sleep）。
    """

    def __init__(self, args):
        super().__init__('goto_and_home_no_timers')

        # ====== 目标与动作参数 ======
        self.target = [float(args.x), float(args.y), float(args.z)]   # [m]
        self.pitch_deg = float(args.pitch)                            # [deg]
        self.move_duration = float(args.move_time)                    # [s]
        self.hold_time = float(args.hold_time)                        # [s]

        # 进给（伸长）配置
        self.approach_axis = args.approach_axis.lower()               # 'x'|'y'|'z'
        self.approach_delta = float(args.approach_delta)              # 米，沿指定轴的增量
        self.approach_time = float(args.approach_time)                # 进给耗时

        # 夹爪配置：最小值=最紧
        self.grip_channel = 10
        self.grip_min_pulse = int(args.grip_min)                      # 最紧
        self.grip_time = float(args.grip_time)                        # 夹紧时间

        # 默认回位设置
        self.home_duration = float(args.home_time)
        # 回家模式：'ik' 或 'pulse'（先 IK，失败再回退到 pulse）
        self.home_mode = getattr(args, 'home_mode', 'ik')
        # IK 回家位姿（可通过命令行覆盖），单位米/度
        self.home_pose = [float(getattr(args, 'home_x', 0.10)), float(getattr(args, 'home_y', 0.00)), float(getattr(args, 'home_z', 0.12))]
        self.home_pitch_deg = float(getattr(args, 'home_pitch', 85.0))
        # 脉宽回家作为兜底（请按你机械臂的实际标定修改）
        self.home_pulses = [(1, 500), (2, 720), (3, 100), (4, 120), (5, 500)]
        # 回位时松开夹爪
        self.home_gripper_pulse = (self.grip_channel, int(args.grip_open))

        # 通信端口
        self.arm_client = self.create_client(SetRobotPose, '/kinematics/set_pose_target')
        self.servo_pub  = self.create_publisher(ServosPosition, '/servo_controller', 1)

        self.get_logger().info('🔧 等待 /kinematics/set_pose_target ...')
        if not self.arm_client.wait_for_service(timeout_sec=10.0):
            self.get_logger().error('❌ 逆解服务未就绪，退出')
            raise RuntimeError('IK service not available')
        self.get_logger().info('✅ 逆解服务就绪')

    # -------------------- 基础：阻塞式 IK --------------------
    def _ik_blocking(self, position, pitch_deg):
        req = SetRobotPose.Request()
        req.position = position
        req.pitch = float(pitch_deg)
        req.pitch_range = [-180.0, 180.0]
        req.resolution = 1.0

        fut: Future = self.arm_client.call_async(req)
        rclpy.spin_until_future_complete(self, fut)
        ok = False
        resp = None
        try:
            resp = fut.result()
            ok = bool(resp and resp.success and resp.pulse and len(resp.pulse) >= 5)
        except Exception as e:
            self.get_logger().error(f'❌ IK 调用异常: {e}')
            ok = False
        return (ok, resp)

    # -------------------- 基础：阻塞式 sleep --------------------
    def _sleep(self, seconds):
        # 小段 sleep，支持 Ctrl+C 更快打断
        end = time.time() + max(0.0, float(seconds))
        while rclpy.ok() and time.time() < end:
            time.sleep(min(0.05, end - time.time()))

    # -------------------- 顺序流程 --------------------
    def run(self):
        # 1) 到目标
        self.get_logger().info(
            f'🎯 目标(base_link): x={self.target[0]:.3f}, y={self.target[1]:.3f}, z={self.target[2]:.3f}, pitch={self.pitch_deg:.1f}°')
        ok, resp = self._ik_blocking(self.target, self.pitch_deg)
        if not ok:
            self.get_logger().error('❌ 无法到达目标点（IK 失败或返回无效），直接回家')
            self._return_home_sync()
            return

        set_servo_position(self.servo_pub, self.move_duration,
                           [(1, resp.pulse[0]),
                            (2, resp.pulse[1]),
                            (3, resp.pulse[2]),
                            (4, resp.pulse[3]),
                            (5, resp.pulse[4])])
        self.get_logger().info(f'🚚 正在移动到目标，用时 {self.move_duration:.2f}s')
        self._sleep(self.move_duration + self.hold_time)

        # 2) 进给（伸长）
        tgt = self.target.copy()
        axis_idx = {'x': 0, 'y': 1, 'z': 2}[self.approach_axis]
        tgt[axis_idx] += self.approach_delta
        self.get_logger().info(
            f'➡️ 进给: axis={self.approach_axis}, delta={self.approach_delta:+.3f} m -> '
            f'({tgt[0]:.3f},{tgt[1]:.3f},{tgt[2]:.3f})')

        ok2, resp2 = self._ik_blocking(tgt, self.pitch_deg)
        if ok2:
            set_servo_position(self.servo_pub, self.approach_time,
                               [(1, resp2.pulse[0]),
                                (2, resp2.pulse[1]),
                                (3, resp2.pulse[2]),
                                (4, resp2.pulse[3]),
                                (5, resp2.pulse[4])])
            self.get_logger().info(f'➡️ 进给运动，用时 {self.approach_time:.2f}s')
            self._sleep(self.approach_time)
        else:
            self.get_logger().warn('⚠️ 进给失败，继续执行夹紧')

        # 3) 夹爪最小值（最紧）
        self.get_logger().info(f'🔒 夹爪收紧到最小值(最紧) → 脉宽 {self.grip_min_pulse}')
        set_servo_position(self.servo_pub, self.grip_time,
                           ((self.grip_channel, self.grip_min_pulse),))
        self._sleep(max(0.5, self.grip_time))

        # 4) 回默认位置
        self._return_home_sync()

    # -------------------- 回默认位置（阻塞） --------------------
    def _return_home_sync(self):
        self.get_logger().info('🏠 返回默认位置（先松爪后移动）')

        # 1) 预先松开夹爪，避免夹紧导致负载/干涉阻滞回家
        try:
            set_servo_position(self.servo_pub, max(0.5, self.home_duration * 0.4), (self.home_gripper_pulse,))
        except Exception as e:
            self.get_logger().warn(f'⚠️ 夹爪松开指令发送失败: {e}')
        self._sleep(max(0.3, self.home_duration * 0.4))

        # 2) 优先尝试 IK 回家（更安全、避免无效脉宽）
        if self.home_mode == 'ik':
            self.get_logger().info(
                f"🧭 IK 回家: (x={self.home_pose[0]:.3f}, y={self.home_pose[1]:.3f}, z={self.home_pose[2]:.3f}, pitch={self.home_pitch_deg:.1f}°) -> {self.home_duration:.2f}s")
            ok, resp = self._ik_blocking(self.home_pose, self.home_pitch_deg)
            if ok and resp and resp.pulse and len(resp.pulse) >= 5:
                try:
                    set_servo_position(self.servo_pub, self.home_duration,
                                       [(1, resp.pulse[0]),
                                        (2, resp.pulse[1]),
                                        (3, resp.pulse[2]),
                                        (4, resp.pulse[3]),
                                        (5, resp.pulse[4])])
                    self._sleep(self.home_duration)
                    self.get_logger().info('✅ 已通过 IK 回到 home')
                    return
                except Exception as e:
                    self.get_logger().warn(f'⚠️ IK 回家执行失败，尝试脉宽兜底: {e}')
            else:
                self.get_logger().warn('⚠️ IK 回家解算失败，尝试脉宽兜底')

        # 3) 脉宽兜底回家
        self.get_logger().info('🔧 使用脉宽兜底回家（请确认 home_pulses 已按实机标定）')
        try:
            set_servo_position(self.servo_pub, max(1.0, self.home_duration), self.home_pulses)
            self._sleep(max(1.0, self.home_duration))
            self.get_logger().info('✅ 脉宽回家完成')
        except Exception as e:
            self.get_logger().error(f'❌ 脉宽回家失败: {e}')
        return

# -------------------- 入口 --------------------

def main():
    parser = argparse.ArgumentParser(description='Go to point -> approach -> grip min -> home (no timers)')

    # 位置参数（可与命名参数二选一，命名优先）
    parser.add_argument('pos_x', nargs='?', type=float, help='target x in base_link [m]')
    parser.add_argument('pos_y', nargs='?', type=float, help='target y in base_link [m]')
    parser.add_argument('pos_z', nargs='?', type=float, help='target z in base_link [m]')

    # 命名参数
    parser.add_argument('--x', type=float, help='target x in base_link [m] (overrides positional x)')
    parser.add_argument('--y', type=float, help='target y in base_link [m] (overrides positional y)')
    parser.add_argument('--z', type=float, help='target z in base_link [m] (overrides positional z)')

    parser.add_argument('--pitch', type=float, default=85.0, help='end-effector pitch [deg]')
    parser.add_argument('--move-time', type=float, default=1.5, help='move duration to target [s]')
    parser.add_argument('--hold-time', type=float, default=0.3, help='hold at target before approach [s]')

    # 进给设置
    parser.add_argument('--approach-axis', type=str, default='z', choices=['x','y','z'],
                        help="axis to approach forward from target (default 'z')")
    parser.add_argument('--approach-delta', type=float, default=-0.03,
                        help='approach distance along axis [m] (e.g., -0.03 along z means向下伸长3cm)')
    parser.add_argument('--approach-time', type=float, default=0.6, help='approach move time [s]')

    # 夹爪设置（最小值=最紧）
    parser.add_argument('--grip-min', type=int, default=680, help='gripper MIN (tightest) pulse')
    parser.add_argument('--grip-time', type=float, default=0.8, help='time to close gripper [s]')
    parser.add_argument('--grip-open', type=int, default=200, help='gripper open pulse for homing')

    # 回家时间
    parser.add_argument('--home-time', type=float, default=1.5, help='home move time [s]')
    # 回家策略与位姿（默认用 IK 回家）
    parser.add_argument('--home-mode', type=str, choices=['ik', 'pulse'], default='ik', help="home 方法: 'ik' 或 'pulse'")
    parser.add_argument('--home-x', type=float, default=0.10, help='home x [m] for IK')
    parser.add_argument('--home-y', type=float, default=0.00, help='home y [m] for IK')
    parser.add_argument('--home-z', type=float, default=0.12, help='home z [m] for IK')
    parser.add_argument('--home-pitch', type=float, default=85.0, help='home pitch [deg] for IK')

    args = parser.parse_args()

    # 解析坐标：命名参数优先
    pos_x = getattr(args, 'pos_x', None)
    pos_y = getattr(args, 'pos_y', None)
    pos_z = getattr(args, 'pos_z', None)

    named_x = getattr(args, 'x', None)
    named_y = getattr(args, 'y', None)
    named_z = getattr(args, 'z', None)

    final_x = named_x if named_x is not None else pos_x
    final_y = named_y if named_y is not None else pos_y
    final_z = named_z if named_z is not None else pos_z

    if final_x is None or final_y is None or final_z is None:
        parser.error("Must provide x, y, z coordinates either as positional arguments or with --x, --y, --z flags")

    # 封装最终参数
    final_args = argparse.Namespace(
        x=final_x,
        y=final_y,
        z=final_z,
        pitch=getattr(args, 'pitch', 85.0),
        move_time=getattr(args, 'move_time', 1.5),
        hold_time=getattr(args, 'hold_time', 0.3),
        approach_axis=getattr(args, 'approach_axis', 'z'),
        approach_delta=getattr(args, 'approach_delta', -0.03),
        approach_time=getattr(args, 'approach_time', 0.6),
        grip_min=getattr(args, 'grip_min', 680),
        grip_time=getattr(args, 'grip_time', 0.8),
        grip_open=getattr(args, 'grip_open', 200),
        home_time=getattr(args, 'home_time', 1.5),
        home_mode=getattr(args, 'home_mode', 'ik'),
        home_x=getattr(args, 'home_x', 0.10),
        home_y=getattr(args, 'home_y', 0.00),
        home_z=getattr(args, 'home_z', 0.12),
        home_pitch=getattr(args, 'home_pitch', 85.0),
    )

    rclpy.init()
    node = GoToAndHome(final_args)
    try:
        node.run()
    except KeyboardInterrupt:
        node.get_logger().info('⏹️ 用户中断')
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()

