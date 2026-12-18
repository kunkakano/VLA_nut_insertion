"""FSM v2（10Hz + 状态触发）：在 v12 基础上缩短固定等待、夹爪闭合改状态触发。

v1 (fsm_view.py) 是 20Hz 原版：GRASP_CLOSE 固定 61 步、SETTLE1/2 各 41 步、RELEASE 61 步。
v2：夹爪闭合到 width<=CLOSE_WIDTH 即抬；SETTLE1/2 缩到 SETTLE1_STEPS/SETTLE2_STEPS；RELEASE 缩到 RELEASE_STEPS。
控制频率由外部 env 决定（10Hz）。

原说明：FSM v12：modpi 朝向对齐 + 手里转向 + 松手套钉（实测 19/20）。

关键决策（都是实测出来的）：
  1. 抓取 yaw 取 modpi：两指夹爪转 180° 等价（左右手互换），target = α 或 α+π
     选离当前近的，避免手腕转超过 90° 时卡在 ±180° 附近收敛不了。
  2. 抓取高度 = 把手中点 + 2.5mm（eef z≈0.8325）：桌面在 z=0.82，手指碰撞体
     最低点比 eef 低 1.1cm；太高夹空、太低顶桌面。下降容差收紧到 4mm 防提前夹空。
  3. 抬起后"手里转"：把把手转到 |角度|≥110°（大致朝 -x），让放螺母时的 eef 在
     x≈0.21（手臂轻松），否则把手朝 +x 时 eef 要伸到 x≈0.30，手臂到伸展极限
     （q4=-0.07 肘关节限位）会卡死。转时按 q7 剩余行程选方向、到限位前停。
  4. 对齐后"松手让螺母靠重力自己套上"（不再让夹爪跟着下降）；对齐积分调小，
     停顿阶段冻结位置防止积分过冲。

流程：
  APPROACH（到把手上方 + 对齐 yaw，夹爪张开，每步重算把手方向）
  → GRASP_DOWN（下降，持续对齐 yaw，容差 4mm / 200 步超时）
  → GRASP_CLOSE（闭合 60 步）
  → LIFT（抬到 CLEAR_Z）
  → ROTATE_HAND（必要时手里转一下把手朝向）
  → SETTLE1（停顿）
  → ALIGN（螺母中心对齐钉子中心，小积分 PID，水平 0.4 限速防 z 下垂）
  → SETTLE2（冻结位置停顿，让摆动衰减）
  → RELEASE（松手，螺母靠重力自己套上）
  → DONE
"""

import numpy as np
import time
import robosuite as suite
from robosuite.controllers import load_controller_config

CLEAR_Z = 0.98    # 水平移动高度（螺母底部 > 钉子顶 0.95）

# ---- v2 可调参数 ----
CLOSE_WIDTH = 0.0325   # 夹爪闭合宽度阈值（0.08 张开 ~ 0.031 闭合）
CLOSE_MAX_STEPS = 30   # 闭合兜底超时
SETTLE1_STEPS = 0
SETTLE2_STEPS = 0
RELEASE_STEPS = 8
VERBOSE = False


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class FSMExpertV2:
    def __init__(self, env, obs):
        self.env = env
        self.state = "APPROACH"
        self.peg2_id = env.sim.model.body_name2id("peg2")
        self.handle_site_id = env.sim.model.site_name2id("RoundNut_handle_site")
        finger_tip_id = env.sim.model.body_name2id("gripper0_finger_joint1_tip")

        eef_z = obs["robot0_eef_pos"][2]
        finger_z = env.sim.data.body_xpos[finger_tip_id][2]
        self.finger_z_offset = eef_z - finger_z
        self.close_steps = 0
        self.release_steps = 0
        self.settle_steps = 0
        self.align_steps = 0
        self.grasp_down_steps = 0
        self.lift_steps = 0
        self.rot_steps = 0
        self.rot_target_yaw = None
        self.hold_eef = None
        self.integral_xy = np.zeros(2)   # 对齐 PID 积分项（只在 ALIGN 阶段用）
        self.integral_z = 0.0
        self.grasp_target = None
        self.lift_target = None
        self.settle_target = None
        self.target_yaw = None

    def _handle_pos(self):
        return self.env.sim.data.site_xpos[self.handle_site_id].copy()

    @staticmethod
    def _cur_yaw(obs):
        x, y, z, w = obs["robot0_eef_quat"]
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def _update_target_yaw(self, obs, hd):
        """在 α 和 α+π 里选离当前夹爪 yaw 最近的那个。"""
        alpha = np.arctan2(hd[1], hd[0])
        cy = self._cur_yaw(obs)
        cands = [alpha + k * np.pi for k in (-2, -1, 0, 1, 2)]
        self.target_yaw = min(cands, key=lambda a: abs(_wrap(a - cy)))

    def _yaw_action(self, obs):
        err = _wrap(self.target_yaw - self._cur_yaw(obs))
        return np.clip(err * 1.0, -1.0, 1.0)

    def _align_xy(self, eef, nut, peg, z):
        """闭环对齐（PID）：比例 + 积分，只在放置阶段用。返回 (action[:3], 误差)。

        水平动作整体限幅 0.4：满速移动时 OSC 跟踪 z 会下垂约 2cm，螺母底会撞钉子
        （钉顶 0.95，eef 需 >0.962）。放慢后 z 能保持，且 z 增益调大。
        """
        error = peg[:2] - nut[:2]
        self.integral_xy += error * 0.05
        self.integral_xy = np.clip(self.integral_xy, -0.3, 0.3)
        action_xy = 0.4 * np.clip(error * 5.0 + self.integral_xy, -1.0, 1.0)
        self.integral_z += (z - eef[2]) * 0.02
        self.integral_z = np.clip(self.integral_z, -0.15, 0.15)
        target_z = np.clip((z - eef[2]) * 5.0 + self.integral_z, -0.5, 0.5)
        action = np.array([action_xy[0], action_xy[1], target_z])
        return action, np.linalg.norm(error)

    def _grasp_target_from(self, nut, handle):
        hd = handle[:2] - nut[:2]
        hd = hd / (np.linalg.norm(hd) + 1e-8)
        grasp_xy = handle[:2] + hd * 0.015
        # 目标 eef 高度 ≈ 把手中点 + 2.5mm：
        # 桌面在 z=0.82，手指碰撞体最低点比 eef 低约 1.1cm，目标太高夹不到、
        # 太低会撞桌面。0.8325 能夹住把手且不撞桌（实测 8/8）。
        grasp_eef_z = handle[2] + 0.0025
        return hd, np.array([grasp_xy[0], grasp_xy[1], grasp_eef_z])

    def act(self, obs):
        eef = obs["robot0_eef_pos"]
        nut = obs["RoundNut_pos"]
        handle = self._handle_pos()
        peg = self.env.sim.data.body_xpos[self.peg2_id]
        action = np.zeros(7)

        if self.state == "APPROACH":
            hd, self.grasp_target = self._grasp_target_from(nut, handle)
            self._update_target_yaw(obs, hd)
            above = self.grasp_target + np.array([0, 0, 0.10])
            action[:3] = self._go_to(eef, above)
            action[3:6] = [0, 0, self._yaw_action(obs)]
            action[6] = -1.0
            if self._reached(eef, above) and abs(self._yaw_action(obs)) < 0.1:
                self.state = "GRASP_DOWN"
                self.grasp_down_steps = 0

        elif self.state == "GRASP_DOWN":
            hd, self.grasp_target = self._grasp_target_from(nut, handle)
            self._update_target_yaw(obs, hd)
            action[:3] = self._go_to(eef, self.grasp_target)
            action[3:6] = [0, 0, self._yaw_action(obs)]
            action[6] = -1.0
            self.grasp_down_steps += 1
            # 容差 4mm（原来 12mm 会提前 1cm 闭合，夹空）；超时兜底防止被桌面挡住死循环
            if self._reached(eef, self.grasp_target, tol=0.004) or self.grasp_down_steps > 200:
                self.state = "GRASP_CLOSE"
                self.close_steps = 0

        elif self.state == "GRASP_CLOSE":
            action[6] = 1.0
            self.close_steps += 1
            gw = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
            width = float(gw[0] - gw[1])
            if width <= CLOSE_WIDTH or self.close_steps >= CLOSE_MAX_STEPS:
                self.state = "LIFT"
                self.lift_steps = 0
                self.lift_target = np.array([self.grasp_target[0], self.grasp_target[1], CLEAR_Z + 0.004])

        elif self.state == "LIFT":
            action[:3] = self._go_to(eef, self.lift_target)
            action[6] = 1.0
            self.lift_steps += 1
            if self._reached(eef, self.lift_target, tol=0.012) or self.lift_steps > 200:
                # 决定是否"手里转"：把把手转到 |角度|≥110°（大致朝 -x），
                # 这样螺母对齐钉子时 eef 只需到 x≈0.21，手臂不会到伸展极限。
                hd = handle[:2] - nut[:2]
                hd = hd / (np.linalg.norm(hd) + 1e-8)
                ang = np.arctan2(hd[1], hd[0])
                W = np.radians(110.0)
                q7 = self.env.robots[0]._joint_positions[6]
                self.rot_target_yaw = None
                if abs(ang) < W:
                    delta = (W - ang) if ang >= 0 else (-W - ang)
                    # yaw 正向转 = q7 减小；yaw 负向转 = q7 增大
                    room = (q7 + 2.897) if delta > 0 else (2.897 - q7)
                    if room < abs(delta) + 0.25:
                        delta = delta - np.sign(delta) * 2 * np.pi
                        room = (q7 + 2.897) if delta > 0 else (2.897 - q7)
                        if room < abs(delta) + 0.25:
                            delta = np.sign(delta) * max(0.0, room - 0.2) * (1 if delta > 0 else -1)
                    self.rot_target_yaw = self._cur_yaw(obs) + delta
                    self.rot_steps = 0
                    self.hold_eef = np.array([eef[0], eef[1], CLEAR_Z + 0.004])
                    self.state = "ROTATE_HAND"
                else:
                    self.hold_eef = np.array([eef[0], eef[1], CLEAR_Z + 0.004])
                    self.state = "SETTLE1"
                    self.settle_steps = 0

        elif self.state == "ROTATE_HAND":
            hd = handle[:2] - nut[:2]
            hd = hd / (np.linalg.norm(hd) + 1e-8)
            ang = np.arctan2(hd[1], hd[0])
            q7 = self.env.robots[0]._joint_positions[6]
            action[:3] = self._go_to(eef, self.hold_eef)
            yaw_err = _wrap(self.rot_target_yaw - self._cur_yaw(obs))
            action[5] = np.clip(yaw_err * 1.0, -1.0, 1.0)
            action[6] = 1.0
            self.rot_steps += 1
            if abs(ang) >= np.radians(110.0) or self.rot_steps > 250 or abs(q7) > 2.70:
                self.hold_eef = np.array([eef[0], eef[1], CLEAR_Z + 0.004])
                self.state = "SETTLE1"
                self.settle_steps = 0

        elif self.state == "SETTLE1":
            # 停顿：保持位置，让螺母摆动衰减
            action[:3] = self._go_to(eef, self.hold_eef)
            action[6] = 1.0
            self.settle_steps += 1
            if self.settle_steps >= SETTLE1_STEPS:
                self.state = "ALIGN"
                self.integral_xy = np.zeros(2)
                self.integral_z = 0.0

        elif self.state == "ALIGN":
            action[:3], err = self._align_xy(eef, nut, peg, CLEAR_Z + 0.004)
            action[6] = 1.0
            self.align_steps += 1
            if VERBOSE and self.align_steps % 25 == 0:
                print(f"  [ALIGN调试] err={err:.4f} eef_z={eef[2]:.3f} nut_xy={np.round(nut[:2],3)} "
                      f"peg_xy={np.round(peg[:2],3)} eef_xy={np.round(eef[:2],3)}")
            if err < 0.006:
                self.state = "SETTLE2"
                self.settle_steps = 0
                self.settle_target = np.array([eef[0], eef[1], CLEAR_Z + 0.004])

        elif self.state == "SETTLE2":
            # 停顿：冻结位置不动（不再用积分推，避免过冲），让摆动衰减后松开
            action[:3] = self._go_to(eef, self.settle_target)
            action[6] = 1.0
            self.settle_steps += 1
            if self.settle_steps >= SETTLE2_STEPS:
                self.state = "RELEASE"
                self.release_steps = 0

        elif self.state == "RELEASE":
            action[6] = -1.0
            self.release_steps += 1
            if self.release_steps >= RELEASE_STEPS:
                self.state = "DONE"

        return action

    def _go_to(self, cur, target, kp=3.0):
        return np.clip((target - cur) * kp, -1.0, 1.0)

    def _reached(self, cur, target, tol=0.012):
        return np.linalg.norm(cur - target) < tol


def main():
    controller_config = load_controller_config(default_controller="OSC_POSE")
    env = suite.make(
        env_name="NutAssemblyRound",
        robots="Panda",
        controller_configs=controller_config,
        has_renderer=True,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        render_camera="agentview",
        horizon=2000,
    )

    obs = env.reset()
    env.render()
    expert = FSMExpert(env, obs)

    prev_state = None
    for step in range(10000):
        action = expert.act(obs)
        obs, reward, done, info = env.step(action)
        env.render()
        time.sleep(0.02)

        if expert.state != prev_state:
            print(f"step {step}: {prev_state} → {expert.state} | "
                  f"eef={np.round(obs['robot0_eef_pos'],3)} nut={np.round(obs['RoundNut_pos'],3)} "
                  f"gripper={np.round(obs['robot0_gripper_qpos'], 3)}")
            prev_state = expert.state

        if env._check_success():
            print(f"\nstep {step}: ✅ 成功！螺母已套到钉子上")
            break
        if done or expert.state == "DONE":
            break

    print(f"\n最终 success = {bool(env._check_success())}")
    env.close()


if __name__ == "__main__":
    main()
