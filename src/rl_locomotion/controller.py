"""M4：组合控制器 —— gait → MPC(50 Hz) → WBC(500 Hz) → τ。

结构参考：
    · Di Carlo 2018 MIT Cheetah：MPC 给 GRF，下层把 GRF 变成关节力矩；
    · legged_control / OCS2 legged_robot：步态 → 接触序列 → MPC → WBC 的两层结构；
    · Raibert 1986：落足点 = 名义足位 + v·T_st/2 + 速度反馈。
只搬结构，代码自写。

分工：
    gait     : 相位 → 接触计划（trot 对角腿）
    MPC      : SRBD 线性模型 + 接触力 QP，输出未来 horizon 的四足力序列
    WBC      : 支撑腿硬接触 + λ 跟踪 MPC；摆动腿 λ=0 + 笛卡尔五次多项式 PD
    本模块   : 相位管理、摆动腿参考轨迹、Raibert 落足点、MPC/WBC 调度
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pinocchio as pin

from .gait import SIDES, TrotGait
from .model import Go2Model
from .mpc import SrbdMpc
from .wbc import Wbc


@dataclass
class ControllerConfig:
    mpc_period: float = 0.02          # 50 Hz
    step_height: float = 0.06         # 摆动腿抬脚高度 [m]
    k_raibert: float = 0.03           # 速度反馈 [s]
    max_reach: float = 0.16           # 落足点相对髋的横向/纵向限幅 [m]
    v_cmd: float = 0.0                # 前进速度指令 [m/s]
    v_ramp: float = 1.0               # 速度指令斜坡时长 [s]
    com_z_ref: float = 0.230


@dataclass
class ControllerInfo:
    stance: np.ndarray
    phase: np.ndarray
    mpc_status: str = "-"
    mpc_ms: float = 0.0
    wbc_status: str = "-"
    wbc_ms: float = 0.0
    force_err: float = 0.0


def _quintic(s: float) -> tuple[float, float, float]:
    """h(s)=10s³−15s⁴+6s⁵ 与一、二阶导（两端速度/加速度为 0）。"""
    s = float(np.clip(s, 0.0, 1.0))
    h = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    hd = 30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4
    hdd = 60 * s - 180 * s ** 2 + 120 * s ** 3
    return h, hd, hdd


def _bump(s: float) -> tuple[float, float, float]:
    """抬脚用的平滑 bump：16 s²(1−s)²，峰值 1，两端值与导数均为 0。"""
    s = float(np.clip(s, 0.0, 1.0))
    b = 16 * s ** 2 * (1 - s) ** 2
    bd = 16 * (2 * s * (1 - s) ** 2 - 2 * s ** 2 * (1 - s))
    bdd = 16 * (2 * (1 - s) ** 2 - 8 * s * (1 - s) + 2 * s ** 2)
    return b, bd, bdd


class TrotController:
    def __init__(self, robot: Go2Model, wbc: Wbc, mpc: SrbdMpc, gait: TrotGait,
                 q_stand: np.ndarray, com_ref: np.ndarray, R_ref: np.ndarray,
                 cfg: ControllerConfig | None = None):
        self.robot = robot
        self.wbc = wbc
        self.mpc = mpc
        self.gait = gait
        self.cfg = cfg or ControllerConfig()
        self.q_stand = q_stand
        self.com_ref = com_ref
        self.R_ref = R_ref
        self.q_j_des = q_stand[robot.leg_q_indices]

        self.hip_fid = [robot.model.getFrameId(f"{s}_hip") for s in SIDES]
        self.foot_fid = [robot.model.getFrameId(f"{s}_foot") for s in SIDES]

        self._prev_stance = np.ones(4, dtype=bool)
        self._p0 = np.zeros((4, 3))
        self._p1 = np.zeros((4, 3))
        self._t0 = np.zeros(4)
        self._ground_z = np.zeros(4)
        self._plan_forces = np.zeros((mpc.cfg.horizon, 4, 3))
        self._plan_pred = np.zeros((0, 12))
        self._plan_t = -1e9
        self._plan_status = "-"
        self._plan_ms = 0.0
        self._x0 = np.zeros(12)

    # ------------------------------------------------------------------
    def _foot_frames(self, q: np.ndarray):
        pin.forwardKinematics(self.robot.model, self.robot.data, q)
        pin.updateFramePlacements(self.robot.model, self.robot.data)
        feet = np.array([self.robot.data.oMf[f].translation for f in self.foot_fid])
        hips = np.array([self.robot.data.oMf[f].translation for f in self.hip_fid])
        return feet, hips

    def _v_now(self, t: float) -> float:
        cfg = self.cfg
        if cfg.v_ramp <= 0:
            return cfg.v_cmd
        return cfg.v_cmd * min(1.0, t / cfg.v_ramp)

    def _raibert_target(self, t: float, i: int, hip: np.ndarray, v_world: np.ndarray) -> np.ndarray:
        """落足点 = 落地时刻的髋位置 + v·T_st/2 + 速度反馈。

        必须把摆动期间机身前移 v·T_sw 算进去；否则足端每周期落后一点，
        1 m/s 时足相对 CoM 会落到 -0.5 m（腿长只有 0.2 m），拖地摔倒。
        """
        cfg = self.cfg
        t_st, t_sw = self.gait.cfg.stance_time, self.gait.cfg.swing_time
        v_cmd = self._v_now(t)
        hip_td = hip + np.array([v_cmd * t_sw, 0.0, 0.0])       # 落地时刻的髋位置（预测）
        offset = np.array([v_cmd * t_st / 2.0 + cfg.k_raibert * (v_world[0] - v_cmd),
                           cfg.k_raibert * v_world[1]])
        offset = np.clip(offset, -cfg.max_reach, cfg.max_reach)
        return np.array([hip_td[0] + offset[0], hip_td[1] + offset[1], self._ground_z[i]])

    def _swing_ref(self, t: float, i: int) -> dict:
        T = self.gait.cfg.swing_time
        s = (t - self._t0[i]) / T
        h, hd, hdd = _quintic(s)
        b, bd, bdd = _bump(s)
        p0, p1 = self._p0[i], self._p1[i]
        dp = p1 - p0
        p = p0 + dp * h
        v = dp * hd / T
        a = dp * hdd / (T * T)
        p[2] += self.cfg.step_height * b
        v[2] += self.cfg.step_height * bd / T
        a[2] += self.cfg.step_height * bdd / (T * T)
        return {"p": p, "v": v, "a": a}

    # ------------------------------------------------------------------
    def update(self, t: float, q: np.ndarray, v: np.ndarray,
               com: np.ndarray, R_base: np.ndarray, v_com_world: np.ndarray) -> tuple[np.ndarray, ControllerInfo]:
        cfg = self.cfg
        stance = self.gait.stance(t)
        feet, hips = self._foot_frames(q)

        # --- 接触切换：记录抬起点 + Raibert 落足点 ---
        for i in range(4):
            if self._prev_stance[i] and not stance[i]:      # 刚进入摆动
                self._p0[i] = feet[i].copy()
                self._ground_z[i] = feet[i][2]
                self._t0[i] = t
                self._p1[i] = self._raibert_target(t, i, hips[i], v_com_world)
            if (not self._prev_stance[i]) and stance[i]:     # 刚落地
                self._p0[i] = feet[i].copy()

        # --- MPC（50 Hz）---
        if t - self._plan_t >= cfg.mpc_period - 1e-9:
            th_err = np.array(pin.log3(R_base @ self.R_ref.T))
            self._x0 = np.r_[com - self.mpc.params.com, th_err, v_com_world, v[3:6]]
            contact = self.gait.contact_plan(t, self.mpc.cfg.horizon, self.mpc.cfg.dt)
            # 每个周期在当前足位重新线性化（力臂随支撑足变化，静态 home 力臂会逼 MPC 饱和）
            self.mpc.update_configuration(feet - com)
            res = self.mpc.solve(self._x0, contact, self._v_now(t))
            self._plan_status = res.status
            self._plan_ms = res.solve_ms
            if res.status == "ok":
                self._plan_forces = res.forces_seq
                self._plan_pred = res.pred
            self._plan_t = t

        # 取 MPC 序列中与当前时刻最接近的一步作为力/轨迹参考
        k_ref = int(np.clip(round((t - self._plan_t) / self.mpc.cfg.dt), 0, self.mpc.cfg.horizon - 1))
        lam_ref = self._plan_forces[k_ref].copy()
        lam_ref[~stance] = 0.0
        # 水平参考用指令积分（MPC 的 p_xy 权重极低，预测值会随意漂，不能当参考）；
        # 高度与垂直速度用 MPC 预测（这正是 MPC 在算的量）。
        # 垂直方向不做前馈：MPC 预测的 v_z 有 -4 cm/s 量级偏差，当参考会持续下沉（已记录）
        v_now = self._v_now(t)
        if cfg.v_ramp > 0 and t < cfg.v_ramp:
            ramp_x = cfg.v_cmd * t * t / (2.0 * cfg.v_ramp)
        else:
            ramp_x = cfg.v_cmd * (t - 0.5 * cfg.v_ramp) if cfg.v_ramp > 0 else cfg.v_cmd * t
        p_des = np.array([self.com_ref[0] + ramp_x, self.com_ref[1], cfg.com_z_ref])
        v_des = np.array([v_now, 0.0, 0.0])

        # --- WBC（500 Hz）---
        swing = {i: self._swing_ref(t, i) for i in range(4) if not stance[i]}
        out = self.wbc.compute(q, v, p_des, self.R_ref, self.q_j_des,
                               stance=stance, lam_ref=lam_ref, swing=swing,
                               v_com_des=v_des)

        self._prev_stance = stance.copy()
        info = ControllerInfo(
            stance=stance, phase=self.gait.phases(t),
            mpc_status=self._plan_status, mpc_ms=self._plan_ms,
            wbc_status=out.status, wbc_ms=out.solve_ms,
            force_err=float(np.linalg.norm(out.lam[stance] - lam_ref[stance])) if stance.any() else 0.0,
        )
        return out.tau, info
