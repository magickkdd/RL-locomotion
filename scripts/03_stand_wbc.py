#!/usr/bin/env python3
"""M3：WBC 闭环站立（Step 1 裸站 30 s；Step 2 横向 20 N×0.15 s 扰动 + 纯 PD 对照）。

固定口径：
  · 站姿目标 = PD(kp=45,kd=1) 稳态 3 s 后记录的姿态（q_stand, CoM, R_base），
    全程不变；数值打印并写入 docs/journal.md。
  · 仿真步长 1 ms；WBC 500 Hz（每 2 步解一次 QP），力矩每个仿真步更新（ZOH）。
  · 模型一致性：质量取 MJCF 15.206 kg、armature/damping 从 MJCF 读、τ 限幅取 ctrlrange。

验收（先定死）：
  稳定段 t>=2 s：CoM 水平偏差最大值 < 2 cm；|roll|,|pitch| < 3°；τ 不超 ctrlrange。
  降级线：站立 10 s、CoM < 5 cm。

输出： logs/stand_wbc.csv（时间序列）、logs/stand_metrics.csv（指标）、logs/stand_wbc.png
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco  # noqa: E402
import pinocchio as pin  # noqa: E402

from rl_locomotion.model import SIDES, Go2Model  # noqa: E402
from rl_locomotion.wbc import Wbc, WbcConfig, plant_params_from_mjcf  # noqa: E402

MJCF = ROOT / "assets/go2/mjcf/scene.xml"
LEG = [f"{s}_{k}_joint" for s in SIDES for k in ("hip", "thigh", "calf")]
STAND_Q = np.array([0.0, 0.9, -1.8] * 4)


class StandSim:
    """MuJoCo ↔ Pinocchio 状态转换（两者约定不同，别混用）。"""

    def __init__(self, xml: Path, dt: float, robot: Go2Model):
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.model.opt.timestep = dt
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)
        self.dt = dt
        self.robot = robot

        jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in LEG]
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in jids])
        self.vadr = np.array([self.model.jnt_dofadr[j] for j in jids])
        trn = np.asarray(self.model.actuator_trnid)[:, 0]
        self.aidx = np.array([int(np.where(trn == j)[0][0]) for j in jids])   # τ(LEG 顺序) -> 执行器
        self.base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.masses = np.array(self.model.body_mass)
        self.mass = float(self.masses[1:].sum())
        self.foot_geom = {s: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, s) for s in SIDES}

    # --- 状态 -------------------------------------------------------------
    def pin_state(self) -> tuple[np.ndarray, np.ndarray]:
        """按名字重排，不依赖两边关节顺序碰巧一致。"""
        d = self.data
        q = np.zeros(self.robot.nq)
        q[:3] = d.qpos[:3]
        q[3:7] = d.qpos[[4, 5, 6, 3]]                       # MuJoCo(w,x,y,z) -> Pinocchio(x,y,z,w)
        q[self.robot.leg_q_indices] = d.qpos[self.qadr]      # 按 LEG 顺序放回
        R = np.array(d.xmat[self.base]).reshape(3, 3)
        v = np.zeros(self.robot.nv)
        v[:3] = R.T @ d.qvel[:3]                            # 线速度：世界 -> 本体
        v[3:6] = d.qvel[3:6]                                # 角速度：两边都是本体系
        v[self.robot.leg_v_indices] = d.qvel[self.vadr]
        return q, v

    def com(self) -> np.ndarray:
        return sum(self.masses[b] * self.data.xipos[b] for b in range(1, self.model.nbody)) / self.mass

    def com_vel_world(self) -> np.ndarray:
        """整机 CoM 速度（世界系；cvel 后三行是线速度）。"""
        return sum(self.masses[b] * self.data.cvel[b][3:6]
                   for b in range(1, self.model.nbody)) / self.mass

    def rpy(self) -> np.ndarray:
        R = np.array(self.data.xmat[self.base]).reshape(3, 3)
        return pin.rpy.matrixToRpy(R)

    def step(self, tau_leg: np.ndarray | None, ext_force=None, ext_torque=None) -> None:
        if tau_leg is not None:
            self.data.ctrl[self.aidx] = tau_leg
        self.data.xfrc_applied[self.base, :3] = 0.0 if ext_force is None else ext_force
        self.data.xfrc_applied[self.base, 3:] = 0.0 if ext_torque is None else ext_torque
        mujoco.mj_step(self.model, self.data)

    def settle(self, seconds: float, kp: float, kd: float) -> None:
        for _ in range(int(round(seconds / self.dt))):
            q = self.data.qpos[self.qadr]
            qd = self.data.qvel[self.robot.leg_v_indices]
            self.step(kp * (STAND_Q - q) - kd * qd)


def run(robot, plant, cfg, sim: StandSim, q_stand: np.ndarray, q_stand_mj: np.ndarray,
        p_des: np.ndarray, R_des: np.ndarray,
        duration: float, perturb: bool, use_wbc: bool, kp: float, kd: float):
    """一次闭环跑；perturb=True 时 t=5 s 施加 20 N × 0.15 s 横向力。

    q_stand 是 Pinocchio 顺序（关节目标），q_stand_mj 是 MuJoCo 原生 qpos（复位用，
    注意两边四元数顺序不同：MuJoCo wxyz / Pinocchio xyzw）。
    """
    mujoco.mj_resetData(sim.model, sim.data)
    sim.data.qpos[:] = q_stand_mj
    sim.data.qvel[:] = 0.0
    mujoco.mj_forward(sim.model, sim.data)

    wbc = Wbc(robot, plant, cfg)
    q_j_des = q_stand[robot.leg_q_indices]
    if use_wbc:
        # 预热：OSQP 首次 setup 不计入控制周期统计（否则会污染 p99）
        q0, v0 = sim.pin_state()
        wbc.compute(q0, v0, p_des, R_des, q_j_des)

    n = int(round(duration / sim.dt))
    wbc_every = int(round(0.002 / sim.dt))            # 500 Hz
    rec_every = int(round(0.01 / sim.dt))             # 100 Hz 记录
    tau = np.zeros(12)
    lam_z = np.nan
    rows = []
    solve_ms = []
    n_infeas = 0
    p_start = sim.com()

    for k in range(n):
        t = k * sim.dt
        if use_wbc and k % wbc_every == 0:
            q, v = sim.pin_state()
            out = wbc.compute(q, v, p_des, R_des, q_j_des)
            tau = np.clip(out.tau, plant.tau_min, plant.tau_max)
            lam_z = float(out.lam[:, 2].sum())
            solve_ms.append(out.solve_ms)
            if out.status != "ok":
                n_infeas += 1

        if not use_wbc:                                # 纯 PD 对照：用当前状态算，再步进
            q_j = sim.data.qpos[sim.qadr]
            qd_j = sim.data.qvel[robot.leg_v_indices]
            tau = kp * (STAND_Q - q_j) - kd * qd_j

        f = np.zeros(3)
        if perturb and 5.0 <= t < 5.15:
            f[1] = 20.0                                # 横向 +y
        sim.step(tau, ext_force=f)

        if k % rec_every == 0:
            com = sim.com()
            rpy = sim.rpy()
            rows.append([t, com[0], com[1], com[2],
                         np.degrees(rpy[0]), np.degrees(rpy[1]),
                         float(np.abs(tau).max()),
                         float(np.linalg.norm(tau)), lam_z])

    return {
        "rows": np.array(rows),
        "solve_ms": np.array(solve_ms),
        "n_infeas": n_infeas,
        "p_des": p_des,
        "p_start": p_start,
    }


def metrics(res, tilt_limit: float = 3.0) -> dict:
    r = res["rows"]
    t = r[:, 0]
    seg = r[t >= 2.0]
    com_err = np.linalg.norm(seg[:, 1:3] - res["p_des"][:2], axis=1)
    tilt = np.max(np.abs(seg[:, 4:6]))
    tau_peak = np.max(seg[:, 6])
    s = res["solve_ms"]
    return {
        "com_max_cm": float(com_err.max() * 100),
        "com_rms_cm": float(np.sqrt(np.mean(com_err ** 2)) * 100),
        "tilt_max_deg": float(tilt),
        "tau_peak_Nm": float(tau_peak),
        "qp_mean_ms": float(s.mean()) if len(s) else 0.0,
        "qp_p99_ms": float(np.percentile(s, 99)) if len(s) else 0.0,
        "qp_max_ms": float(s.max()) if len(s) else 0.0,
        "qp_over_2ms": int(np.sum(s > 2.0)) if len(s) else 0,
        "n_infeasible": int(res["n_infeas"]),
        "final_com_cm": float(np.linalg.norm(seg[-1, 1:3] - res["p_des"][:2]) * 100),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--sim-dt", type=float, default=0.001)
    ap.add_argument("--kp", type=float, default=float(os.environ.get("KP", "45")))
    ap.add_argument("--kd", type=float, default=float(os.environ.get("KD", "1")))
    ap.add_argument("--logdir", type=Path, default=ROOT / "logs")
    args = ap.parse_args()
    args.logdir.mkdir(parents=True, exist_ok=True)

    robot = Go2Model()
    plant = plant_params_from_mjcf(MJCF, robot)
    cfg = WbcConfig()
    sim = StandSim(MJCF, args.sim_dt, robot)

    # --- 固定站姿目标：PD 稳态 3 s ---
    sim.settle(3.0, args.kp, args.kd)
    q_stand, _ = sim.pin_state()
    q_stand_mj = sim.data.qpos.copy()          # MuJoCo 原生顺序，用于复位
    p_des = sim.com()
    R_des = np.array(sim.data.xmat[sim.base]).reshape(3, 3).copy()
    print("=== 固定站姿目标（PD 稳态 3 s 后记录，全程不变）===")
    print(f"CoM = {p_des.round(4)} m   base z = {sim.data.qpos[2]:.4f} m")
    print(f"腿关节 [deg] = {np.degrees(q_stand[robot.leg_q_indices]).round(2)}")

    configs = [
        ("step1_wbc", dict(perturb=False, use_wbc=True)),
        ("step2_wbc_perturb", dict(perturb=True, use_wbc=True)),
        ("step2_pd_perturb", dict(perturb=True, use_wbc=False)),
    ]
    results = {}
    for name, kw in configs:
        t0 = time.perf_counter()
        results[name] = run(robot, plant, cfg, sim, q_stand, q_stand_mj, p_des, R_des,
                            args.duration, kp=args.kp, kd=args.kd, **kw)
        print(f"[{name}] 完成，用时 {time.perf_counter()-t0:.1f} s")

    # --- CSV ---
    series = args.logdir / "stand_wbc.csv"
    with series.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "t", "com_x", "com_y", "com_z", "roll_deg", "pitch_deg",
                    "tau_absmax", "tau_norm", "lam_z_sum"])
        for name, res in results.items():
            for row in res["rows"]:
                w.writerow([name, *row])

    mrows = []
    for name, res in results.items():
        m = metrics(res)
        m["run"] = name
        mrows.append(m)
    mfile = args.logdir / "stand_metrics.csv"
    with mfile.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(mrows[0].keys()))
        w.writeheader()
        w.writerows(mrows)

    # --- 图 ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
    styles = {"step1_wbc": ("C0", "WBC 站立"), "step2_wbc_perturb": ("C1", "WBC+扰动"),
              "step2_pd_perturb": ("C3", "PD+扰动")}
    for name, res in results.items():
        r = res["rows"]
        c, lab = styles[name]
        axs[0].plot(r[:, 0], (r[:, 1] - p_des[0]) * 100, c, lw=1.2, label=lab)
        axs[1].plot(r[:, 0], (r[:, 2] - p_des[1]) * 100, c, lw=1.2, label=lab)
        axs[2].plot(r[:, 0], np.hypot(r[:, 4], r[:, 5]), c, lw=1.2, label=lab)
    for ax, lab, unit in ((axs[0], "CoM x - target", "cm"), (axs[1], "CoM y - target", "cm"),
                          (axs[2], "tilt (roll,pitch)", "deg")):
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("t [s]")
        ax.set_ylabel(f"{lab} [{unit}]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axs[1].axvspan(5.0, 5.15, color="k", alpha=0.1)
    fig.suptitle("M3 WBC standing (perturbation 20 N x 0.15 s at t=5 s)")
    fig.tight_layout()
    fig.savefig(args.logdir / "stand_wbc.png", dpi=140)

    # --- 报告 ---
    print("\n=== 指标（稳定段 t>=2 s）===")
    print(f"{'run':<20} {'CoM max[cm]':>11} {'CoM rms[cm]':>11} {'tilt[deg]':>9} "
          f"{'tau peak':>8} {'QP mean/p99[max] ms':>22} {'infeas':>6} {'>2ms':>5}")
    for m in mrows:
        print(f"{m['run']:<20} {m['com_max_cm']:>11.2f} {m['com_rms_cm']:>11.2f} "
              f"{m['tilt_max_deg']:>9.2f} {m['tau_peak_Nm']:>8.1f} "
              f"{m['qp_mean_ms']:>7.3f}/{m['qp_p99_ms']:.3f} [{m['qp_max_ms']:.3f}] "
              f"{m['n_infeasible']:>6} {m['qp_over_2ms']:>5}")

    m1 = mrows[0]
    m2 = [m for m in mrows if m["run"] == "step2_wbc_perturb"][0]
    m3 = [m for m in mrows if m["run"] == "step2_pd_perturb"][0]
    ok1 = m1["com_max_cm"] < 2.0 and m1["tilt_max_deg"] < 3.0
    ok_deg = m1["com_max_cm"] < 5.0
    print("\n验收（Step1：CoM<2 cm 且 tilt<3°）：", "PASS" if ok1 else ("降级线内" if ok_deg else "FAIL"))
    print(f"Step2 WBC  vs PD：CoM max {m2['com_max_cm']:.2f} vs {m3['com_max_cm']:.2f} cm，"
          f"tilt {m2['tilt_max_deg']:.2f} vs {m3['tilt_max_deg']:.2f}°，"
          f"τ峰值 {m2['tau_peak_Nm']:.1f} vs {m3['tau_peak_Nm']:.1f} N·m")
    print(f"CSV : {series}\n      {mfile}\nPNG : {args.logdir / 'stand_wbc.png'}")
    return 0 if ok1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
