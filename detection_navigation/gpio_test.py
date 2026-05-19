import Jetson.GPIO as GPIO
import time
from Jetson.GPIO import PWM as BasePWM  # 基类

class AdvancedPWM(BasePWM):
    """不改系统文件，直接在工程里扩展 Jetson.GPIO.PWM"""
    def set_duty_immediate(self, duty_percent: float):
        if not (0.0 <= duty_percent <= 100.0):
            raise ValueError("0..100%")
        period_ns = self._period_ns
        duty_ns = int(period_ns * duty_percent / 100.0)
        # 走硬件 PWM 的“立即生效”写法：禁用→写→启用
        GPIO._disable_pwm(self._ch_info)
        GPIO._set_pwm_duty_cycle(self._ch_info, duty_ns)
        GPIO._enable_pwm(self._ch_info)
        # 同步内部状态
        self._duty_cycle_percent = duty_percent
        self._duty_cycle_ns = duty_ns
        self._started = True

    def set_freq_duty_immediate(self, freq_hz: float, duty_percent: float):
        if freq_hz <= 0: raise ValueError(">0")
        if not (0.0 <= duty_percent <= 100.0): raise ValueError("0..100%")
        period_ns = int(1_000_000_000 / freq_hz)
        duty_ns = min(int(period_ns * duty_percent / 100.0), period_ns)
        GPIO._disable_pwm(self._ch_info)
        # 先把 duty 清 0，再改 period，避免“旧 duty > 新 period”报错
        GPIO._set_pwm_duty_cycle(self._ch_info, 0)
        GPIO._set_pwm_period(self._ch_info, period_ns)
        GPIO._set_pwm_duty_cycle(self._ch_info, duty_ns)
        GPIO._enable_pwm(self._ch_info)
        self._frequency_hz = freq_hz
        self._period_ns = period_ns
        self._duty_cycle_percent = duty_percent
        self._duty_cycle_ns = duty_ns
        self._started = True

    def set_pulse_width_ms(self, pulse_ms: float, immediate=True):
        if pulse_ms < 0: raise ValueError(">=0")
        period_ms = self._period_ns / 1e6
        if period_ms <= 0:
            raise RuntimeError("请先 start() 或 ChangeFrequency() 设定频率")
        duty = max(0.0, min(100.0, 100.0 * pulse_ms / period_ms))
        if immediate:
            self.set_duty_immediate(duty)
        else:
            self.ChangeDutyCycle(duty)

    def get_state(self) -> dict:
        en = int(open(GPIO._pwm_enable_path(self._ch_info)).read().strip())
        period_ns = int(open(GPIO._pwm_period_path(self._ch_info)).read().strip())
        duty_ns = int(open(GPIO._pwm_duty_cycle_path(self._ch_info)).read().strip())
        pol_path = GPIO._pwm_path(self._ch_info) + "/polarity"
        polarity = open(pol_path).read().strip() if os.path.exists(pol_path) else "unknown"
        return {
            "enabled": bool(en),
            "period_ns": period_ns,
            "duty_ns": duty_ns,
            "duty_percent": (100.0 * duty_ns / period_ns) if period_ns else 0.0,
            "frequency_hz": (1e9 / period_ns) if period_ns else 0.0,
            "polarity": polarity,
        }
GPIO.cleanup()

# 使用物理引脚编号（BOARD）
GPIO.setmode(GPIO.BOARD)

pwm_pin = 15   # 举例，Jetson Nano 的 33 脚可配置为 PWM
GPIO.setup(pwm_pin, GPIO.OUT)

# 建立 PWM 对象，频率 1000Hz
pwm = GPIO.PWM(pwm_pin, 5)
#pwm.start(100)  # 初始占空比50%

try:
    while True:
        #time.sleep(0.5)
        #continue
        #pwm.set_duty_immediate(7)  # 初始占空比50%
        pwm.start(17)
        # pwm.ChangeDutyCycle(7)
        print(1, time.time())
        time.sleep(0.2)

        print(2, time.time())
        pwm.stop()
        #pwm.set_duty_immediate(0)

        #time.sleep(1)

        # 修改占空比
        # pwm.ChangeDutyCycle(1)
        # 运行时修改频率
        # pwm.ChangeFrequency(2)
except KeyboardInterrupt:
    GPIO.cleanup()
    pass

# 关闭定时器
pwm.stop()
GPIO.cleanup()

# GPIO.setmode(GPIO.BOARD)   # 物理引脚编号
# GPIO.setup(40, GPIO.OUT)    # 设置引脚为输出
# GPIO.output(40, 0)
# while True:
#
#     # print(GPIO.input(31))
#     time.sleep(2)
#     # GPIO.output(6 , GPIO.LOW)
#     # time.sleep(2)
#     # print(123)

# print('led blink at 5hz')
# LED_PIN = 24  # LED对应引脚号
#
# mode = GPIO.getmode()
# if mode == 1 or mode is None:  # 是否已经设置引脚编码
#     GPIO.setmode(GPIO.BCM)  # 设为BCM编码
#
# GPIO.setwarnings(False)  # 关闭警告打印
#
# GPIO.setup(LED_PIN, GPIO.OUT)  # 设置引脚为输出模式
#
#
# def on():
#     GPIO.output(LED_PIN, 0)
#
#
# def off():
#     GPIO.output(LED_PIN, 1)
#
#
# def set(new_state):
#     GPIO.output(LED_PIN, new_state)
#
#
# try:
#     while True:
#         on()  # led亮
#         time.sleep(0.1)  # 延时
#         off()  # led灭
#         time.sleep(0.1)
# except KeyboardInterrupt:
#     off()  # 关闭程序时将led熄灭

