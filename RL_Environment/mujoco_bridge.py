"""MuJoCo 桥：替代上游 sim_utils.py（Isaac Gym），给 RobotRunner* 提供状态。

约定（与上游 bridge_MPC_to_RL=True 分支完全一致，错一个就翻车）：
  · 四元数：上游用 (x, y, z, w)；MuJoCo qpos 是 (w, x, y, z) —— 必须重排
  · 关节：按名字映射，禁止裸拷数组（MuJoCo 树序 FL,FR,RL,RR；上游 leg 0..3 由 configs 决定）
  · 力矩：经 actuator_trnid 按名字下发
  · 角速度：上游要世界系；MuJoCo free joint 给的是本体系 → R @ ω_body
"""

from __future__ import annotations

import pathlib

import numpy as np
import yaml

import mujoco

ROOT = pathlib.Path(__file__).resolve().parents[1]


class Go2MuJoCo:
    def __init__(self, cfg_path: str | pathlib.Path | None = None):
        cfg_path = pathlib.Path(cfg_path) if cfg_path else ROOT / "configs/go2.yaml"
        with open(cfg_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.model = mujoco.MjModel.from_xml_path(str(ROOT / self.cfg["assets"]["mjcf"]))
        self.model.opt.timestep = float(self.cfg["control"]["sim_dt"])
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)

        order = self.cfg["joints"]["order"]
        per_leg = self.cfg["joints"]["per_leg"]
        self.joint_names = [tpl.format(side=s) for s in order for tpl in per_leg]
        # 按名字解析：qpos 地址 / dof 地址 / 执行器（actuator_trnid）
        self.qadr = np.array([
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in self.joint_names])
        self.vadr = np.array([
            self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in self.joint_names])
        trn = np.asarray(self.model.actuator_trnid)[:, 0]
        self.aidx = np.array([
            int(np.where(trn == mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n))[0][0])
            for n in self.joint_names])

        self.base_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.foot_geom = {
            s: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, s)
            for s in ("FL", "FR", "RL", "RR")}
        self.masses = np.array(self.model.body_mass)
        self.mass = float(self.masses[1:].sum())
        self.tau_lo = np.array([self.cfg["limits"]["tau_min"] * 4]).reshape(4, 3)
        self.tau_hi = np.array([self.cfg["limits"]["tau_max"] * 4]).reshape(4, 3)

        self.reset()

    # ------------------------------------------------------------------
    def reset(self, base_z: float | None = None) -> None:
        d = self.data
        mujoco.mj_resetData(self.model, d)
        stance = self.cfg["stance"]
        d.qpos[:] = 0.0
        d.qpos[2] = float(base_z if base_z is not None else stance["base_height"])
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]          # MuJoCo: (w,x,y,z)
        d.qpos[self.qadr] = np.array(stance["joint_angles"] * 4)
        d.qvel[:] = 0.0
        mujoco.mj_forward(self.model, d)

    def step(self) -> None:
        mujoco.mj_step(self.model, self.data)

    def apply(self, tau12: np.ndarray) -> None:
        """tau12 按上游 leg 顺序展开的 12 维关节力矩。"""
        tau = np.asarray(tau12, dtype=float).reshape(12)
        tau = np.clip(tau, self.tau_lo.reshape(-1), self.tau_hi.reshape(-1))
        self.data.ctrl[self.aidx] = tau

    # ------------------------------------------------------------------
    def base_rpy(self) -> np.ndarray:
        R = np.array(self.data.xmat[self.base_bid]).reshape(3, 3)
        return np.array([
            np.arctan2(R[2, 1], R[2, 2]),
            -np.arcsin(np.clip(R[2, 0], -1.0, 1.0)),
            np.arctan2(R[1, 0], R[0, 0])])

    def com(self) -> np.ndarray:
        return sum(self.masses[b] * self.data.xipos[b]
                   for b in range(1, self.model.nbody)) / self.mass

    def foot_positions(self) -> np.ndarray:
        """四足 geom 位置，按 (FL,FR,RL,RR)。"""
        return np.array([self.data.geom_xpos[self.foot_geom[s]] for s in ("FL", "FR", "RL", "RR")])

    def contact_forces(self) -> np.ndarray:
        """每足的法向力（从 contact 帧算，不假设有力传感器），(4,) 按 FL,FR,RL,RR。"""
        out = {s: 0.0 for s in ("FL", "FR", "RL", "RR")}
        res = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            for s, g in self.foot_geom.items():
                if c.geom1 == g or c.geom2 == g:
                    mujoco.mj_contactForce(self.model, self.data, i, res)
                    out[s] += abs(float(res[0]))
                    break
        return np.array([out[s] for s in ("FL", "FR", "RL", "RR")])

    # ------------------------------------------------------------------
    def states(self) -> tuple[np.ndarray, np.ndarray]:
        """返回 (dof_states(12,2), body_states(13,))，与上游 bridge_MPC_to_RL=True 分支一致。"""
        d = self.data
        dof = np.zeros((12, 2))
        dof[:, 0] = d.qpos[self.qadr]
        dof[:, 1] = d.qvel[self.vadr]

        R = np.array(d.xmat[self.base_bid]).reshape(3, 3)
        body = np.zeros(13)
        body[0:3] = d.qpos[0:3]
        body[3:7] = d.qpos[[4, 5, 6, 3]]            # MuJoCo(w,x,y,z) -> 上游(x,y,z,w)
        body[7:10] = d.qvel[0:3]                    # MuJoCo 线速度已是世界系
        body[10:13] = R @ d.qvel[3:6]               # 角速度：本体系 -> 世界系
        return dof, body
