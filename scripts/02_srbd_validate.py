#!/usr/bin/env python3
"""M2 验收：SRBD 线性/非线性模型 vs MuJoCo 真值的 0.5 s 开环预测。

实验协议（固定）：
  · 线性化点：home q、v=0（`srbd_params_from_mjcf` 只在这一处求参数）
  · 主口径起点：home（机身 z=0.27，足端离地 3.6 mm）——与线性化点一致
  · 扰动：机身 +x 力 25 N·sin(πt/T) + 绕 y 力矩 1 N·m·sin(πt/T)
  · PD 力矩保持 kp=45, kd=1（M0 基线）；每 2 ms 记录 CoM/姿态/λ
  · 输入：同一组实测 λ(t)；模型开环积分，不与真值交换状态

对比模型：
  srbd_nl           非线性（RK4 2 ms，输入每 2 ms 更新）
  srbd_lin_cont     连续 A/B（RK4 2 ms）
  srbd_lin_zoh50    离散 Ad/Bd（50 Hz ZOH，MPC 口径）——主指标
  srbd_lin_zoh2ms   离散 Ad/Bd（500 Hz）——证明 50 Hz 误差来自采样率而非实现
  srbd_nl_urdf_mass 非线性 + URDF 质量（16.087 kg）——量化 0.881 kg 账面偏差

归因诊断（不进主指标）：
  start=settled：先 PD 稳态 2 s 再施加扰动，用于分离「接触建立瞬态」
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco  # noqa: E402

from rl_locomotion.model import SIDES, Go2Model  # noqa: E402
from rl_locomotion.simplified import (  # noqa: E402
    angle_between,
    exp3,
    log3,
    srbd_discretize,
    srbd_integrate,
    srbd_linearize,
    srbd_params_from_mjcf,
    srbd_params_from_pinocchio,
)

MJCF = ROOT / "assets/go2/mjcf/scene.xml"
LEG_JOINTS = [f"{s}_{k}_joint" for s in SIDES for k in ("hip", "thigh", "calf")]
STAND_Q = np.array([0.0, 0.9, -1.8] * 4)


# ---------------------------------------------------------------------------
# MuJoCo
# ---------------------------------------------------------------------------
class Sim:
    def __init__(self, xml: Path, kp: float, kd: float):
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        self.kp, self.kd = kp, kd
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        # 必须 forward 一次：xmat/xipos/cvel 在 mj_forward 之前全为零，
        # 直接读取会静默得到「CoM=0、姿态=零矩阵」。
        mujoco.mj_forward(self.model, self.data)

        jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in LEG_JOINTS]
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in jids])
        self.vadr = np.array([self.model.jnt_dofadr[j] for j in jids])
        trn = np.asarray(self.model.actuator_trnid)[:, 0]
        self.aidx = np.array([int(np.where(trn == j)[0][0]) for j in jids])

        self.base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.foot_geom = {s: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, s) for s in SIDES}
        self.mass = float(self.model.body_mass[1:].sum())
        self.masses = np.array(self.model.body_mass)
        self.res = np.zeros(6)

    def step(self, ext_force: np.ndarray, ext_torque: np.ndarray) -> None:
        d = self.data
        d.ctrl[self.aidx] = self.kp * (STAND_Q - d.qpos[self.qadr]) - self.kd * d.qvel[self.vadr]
        d.xfrc_applied[self.base, :3] = ext_force
        d.xfrc_applied[self.base, 3:] = ext_torque
        mujoco.mj_step(self.model, d)

    def com(self) -> np.ndarray:
        return sum(self.masses[b] * self.data.xipos[b] for b in range(1, self.model.nbody)) / self.mass

    def com_vel(self) -> np.ndarray:
        return sum(self.masses[b] * self.data.cvel[b][3:6] for b in range(1, self.model.nbody)) / self.mass

    def base_rot(self) -> np.ndarray:
        return np.array(self.data.xmat[self.base]).reshape(3, 3)

    def base_omega(self) -> np.ndarray:
        return np.array(self.data.qvel[3:6])       # 本体系（已用最小模型验证）

    def contact_forces(self) -> np.ndarray:
        out = np.zeros((4, 3))
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            for k, side in enumerate(SIDES):
                if c.geom1 == self.foot_geom[side] or c.geom2 == self.foot_geom[side]:
                    mujoco.mj_contactForce(self.model, self.data, i, self.res)
                    out[k] += c.frame.reshape(3, 3).T @ self.res[:3]
                    break
        return out


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def pose_errors(p_pred, th_pred, p_true, th_true):
    """位移误差（消掉标称偏置）与姿态误差。"""
    dp_pred = p_pred - p_pred[0]
    dp_true = p_true - p_true[0]
    pos_err = np.linalg.norm(dp_pred - dp_true, axis=1)
    att_err = np.array([angle_between(exp3(a), exp3(b)) for a, b in zip(th_pred, th_true)])
    return (
        float(np.sqrt(np.mean(pos_err ** 2))),
        float(np.degrees(np.sqrt(np.mean(att_err ** 2)))),
        float(pos_err[-1]),
        float(np.degrees(att_err[-1])),
    )


# ---------------------------------------------------------------------------
# 真值
# ---------------------------------------------------------------------------
def settle_for(sim: Sim, seconds: float, dt: float) -> None:
    for _ in range(int(round(seconds / dt))):
        sim.step(np.zeros(3), np.zeros(3))


def run_truth(sim: Sim, T: int, dt: float, duration: float, fx: float, tauy: float,
              com_ref: np.ndarray, R_ref: np.ndarray) -> dict:
    p = np.zeros((T + 1, 3))
    th = np.zeros((T + 1, 3))
    lam = np.zeros((T + 1, 4, 3))
    exf = np.zeros((T + 1, 3))
    ext = np.zeros((T + 1, 3))
    p[0] = sim.com()
    th[0] = log3(sim.base_rot() @ R_ref.T)
    lam[0] = sim.contact_forces()
    v0 = sim.com_vel()          # 初始速度必须在扰动循环之前取
    w0 = sim.base_omega()

    for k in range(1, T + 1):
        t = (k - 1) * dt
        shape = float(np.sin(np.pi * min(t / duration, 1.0)))
        f = np.array([fx * shape, 0.0, 0.0])
        tau = np.array([0.0, tauy * shape, 0.0])
        exf[k - 1], ext[k - 1] = f, tau
        sim.step(f, tau)
        p[k] = sim.com()
        th[k] = log3(sim.base_rot() @ R_ref.T)
        lam[k] = sim.contact_forces()

    x0 = np.r_[p[0] - com_ref, th[0], v0, w0]
    return {"p": p, "th": th, "lam": lam, "exf": exf, "ext": ext, "x0": x0}


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------
def ext_wrench(params, th, f, tau):
    r_world = exp3(th) @ params.base_com_offset
    return f, tau + np.cross(r_world, f)


def run_nonlinear(params, truth, dt):
    T = len(truth["lam"]) - 1
    ef = np.zeros((T, 3))
    em = np.zeros((T, 3))
    for k in range(T):
        ef[k], em[k] = ext_wrench(params, truth["th"][k], truth["exf"][k], truth["ext"][k])
    xs = srbd_integrate(params, truth["x0"], truth["lam"][:T], dt, ext_seq=(ef, em))
    return params.com + xs[:, 0:3], xs[:, 3:6]


def run_linear(params, truth, dt, dt_mpc):
    A, B = srbd_linearize(params)
    B_ext = np.zeros((12, 6))
    B_ext[6:9, 0:3] = np.eye(3) / params.mass
    B_ext[9:12, 3:6] = np.linalg.inv(params.inertia)
    T = len(truth["lam"]) - 1

    x = truth["x0"].copy()
    p_c = np.zeros((T + 1, 3))
    th_c = np.zeros((T + 1, 3))
    p_c[0], th_c[0] = params.com + x[:3], x[3:6]
    for k in range(T):
        u = (truth["lam"][k] - params.nominal_forces).reshape(-1)
        fe, te = ext_wrench(params, x[3:6], truth["exf"][k], truth["ext"][k])
        wext = np.r_[fe, te]

        def f(xx):
            return A @ xx + B @ u + B_ext @ wext

        h = dt
        k1 = f(x); k2 = f(x + 0.5 * h * k1); k3 = f(x + 0.5 * h * k2); k4 = f(x + h * k3)
        x = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        p_c[k + 1], th_c[k + 1] = params.com + x[:3], x[3:6]

    Ad, Bd = srbd_discretize(A, B, dt_mpc)
    _, B_ext_d = srbd_discretize(A, B_ext, dt_mpc)
    step_of = max(1, int(round(dt_mpc / dt)))
    x = truth["x0"].copy()
    p_d = np.zeros((T + 1, 3))
    th_d = np.zeros((T + 1, 3))
    p_d[0], th_d[0] = params.com + x[:3], x[3:6]
    for k in range(T):
        # 状态只在 dt_mpc 网格上推进；中间采样保持。
        if k % step_of == 0:
            u = (truth["lam"][k] - params.nominal_forces).reshape(-1)
            fe, te = ext_wrench(params, x[3:6], truth["exf"][k], truth["ext"][k])
            x = Ad @ x + Bd @ u + B_ext_d @ np.r_[fe, te]
        p_d[k + 1], th_d[k + 1] = params.com + x[:3], x[3:6]

    return (p_c, th_c), (p_d, th_d)


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=0.5)
    ap.add_argument("--dt-mpc", type=float, default=0.02)
    ap.add_argument("--settle", type=float, default=2.0, help="归因诊断前的稳态时长 [s]")
    ap.add_argument("--fx", type=float, default=25.0)
    ap.add_argument("--tauy", type=float, default=1.0)
    ap.add_argument("--kp", type=float, default=float(os.environ.get("KP", "45")))
    ap.add_argument("--kd", type=float, default=float(os.environ.get("KD", "1")))
    ap.add_argument("--logdir", type=Path, default=ROOT / "logs")
    args = ap.parse_args()

    args.logdir.mkdir(parents=True, exist_ok=True)
    pm = srbd_params_from_mjcf(MJCF)
    pu = srbd_params_from_pinocchio(Go2Model())
    A, _ = srbd_linearize(pm)
    lambda_max = float(np.max(np.linalg.eigvals(A).real))

    rows = []
    home_series = None

    for start in ("home", "settled"):
        sim = Sim(MJCF, args.kp, args.kd)
        dt = float(sim.model.opt.timestep)
        T = int(round(args.duration / dt))

        # 线性化点：home（固定口径）或稳态构型（归因诊断）
        if start == "settled":
            settle_for(sim, args.settle, dt)
            params = srbd_params_from_mjcf(MJCF, sim.data.qpos.copy())
        else:
            params = pm
        R_ref = sim.base_rot()
        truth = run_truth(sim, T, dt, args.duration, args.fx, args.tauy,
                          com_ref=params.com, R_ref=R_ref)

        p_nl, th_nl = run_nonlinear(params, truth, dt)
        (p_c, th_c), (p_d50, th_d50) = run_linear(params, truth, dt, args.dt_mpc)
        (_, _), (p_d2, th_d2) = run_linear(params, truth, dt, dt)

        models = {
            "srbd_nl": (p_nl, th_nl),
            "srbd_lin_cont": (p_c, th_c),
            "srbd_lin_zoh50": (p_d50, th_d50),
            "srbd_lin_zoh2ms": (p_d2, th_d2),
        }
        if start == "home":
            p_u, th_u = run_nonlinear(pu, truth, dt)
            models["srbd_nl_urdf_mass"] = (p_u, th_u)
        for name, (p, th) in models.items():
            pr, ar, pf_, af = pose_errors(p, th, truth["p"], truth["th"])
            dp_true = float(np.linalg.norm(truth["p"][-1] - truth["p"][0]))
            rows.append({
                "start": start, "model": name,
                "pos_rmse_m": pr, "att_rmse_deg": ar,
                "pos_final_m": pf_, "att_final_deg": af,
                "pos_final_rel": pf_ / max(dp_true, 1e-3),
            })
        # t=0 的力旋量残差：不稳定模态会把它放大 e^{λmax·T}≈500 倍，
        # 所以这个数决定了开环姿态预测的下限。
        lam0 = truth["lam"][0]
        F0 = lam0.sum(axis=0) - np.array([0.0, 0.0, params.mass * 9.81])
        M0 = np.sum(np.cross(params.foot_arms, lam0), axis=0)
        imbalance = {"start": start, "F_res_N": float(np.linalg.norm(F0)),
                     "M_res_Nm": float(np.linalg.norm(M0))}
        print(f"[wrench] start={start}: |Σf-mg|={imbalance['F_res_N']:.3f} N, "
              f"|Σr×f|={imbalance['M_res_Nm']:.4f} N·m")
        if start == "home":
            home_series = (truth, p_nl, th_nl, p_d50, th_d50, dt)

    metrics_csv = args.logdir / "srbd_validation.csv"
    with metrics_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    truth, p_nl, th_nl, p_d50, th_d50, dt = home_series
    T = len(truth["p"]) - 1
    series_csv = args.logdir / "srbd_series.csv"
    with series_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "x_mj", "z_mj", "pitch_mj", "x_nl", "z_nl", "pitch_nl",
                    "x_lin_zoh50", "z_lin_zoh50", "pitch_lin_zoh50"])
        for k in range(T + 1):
            w.writerow([k * dt,
                        truth["p"][k, 0], truth["p"][k, 2], np.degrees(truth["th"][k, 1]),
                        p_nl[k, 0], p_nl[k, 2], np.degrees(th_nl[k, 1]),
                        p_d50[k, 0], p_d50[k, 2], np.degrees(th_d50[k, 1])])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(T + 1) * dt
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    panels = [
        (axs[0], truth["p"][:, 0], p_nl[:, 0], p_d50[:, 0], "CoM x", "m"),
        (axs[1], truth["p"][:, 2], p_nl[:, 2], p_d50[:, 2], "CoM z", "m"),
        (axs[2], np.degrees(truth["th"][:, 1]), np.degrees(th_nl[:, 1]),
         np.degrees(th_d50[:, 1]), "pitch", "deg"),
    ]
    for ax, mj, nl, lin, label, unit in panels:
        ax.plot(t, mj, "k-", lw=2, label="MuJoCo")
        ax.plot(t, nl, "C1--", label="SRBD nl")
        ax.plot(t, lin, "C2:", label="SRBD lin 50Hz")
        ax.set_xlabel("t [s]")
        ax.set_ylabel(f"{label} [{unit}]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"SRBD open-loop vs MuJoCo (0.5 s, F={args.fx} N, tau={args.tauy} N·m)")
    fig.tight_layout()
    fig.savefig(args.logdir / "srbd_validation.png", dpi=140)

    print("=== SRBD 参数 ===")
    print(f"MJCF : m={pm.mass:.4f} kg  I_diag={np.diag(pm.inertia).round(4)}")
    print(f"URDF : m={pu.mass:.4f} kg  Δm={pu.mass - pm.mass:.4f} kg")
    print(f"标称力 [N]: " + ", ".join(f"{s}={f[2]:.2f}" for s, f in zip(SIDES, pm.nominal_forces)))
    print(f"A 的最大实部特征值 = {lambda_max:.2f} 1/s（不稳定姿态模态，时间常数 {1/lambda_max*1000:.0f} ms）")

    print("\n=== 开环预测误差 ===")
    print(f"{'start':<8} {'model':<20} {'pos RMSE[m]':>12} {'att RMSE[deg]':>13} "
          f"{'pos end[m]':>11} {'att end[deg]':>12}")
    for r in rows:
        print(f"{r['start']:<8} {r['model']:<20} {r['pos_rmse_m']:>12.5f} {r['att_rmse_deg']:>13.2f} "
              f"{r['pos_final_m']:>11.5f} {r['att_final_deg']:>12.2f}")

    d = {(r["start"], r["model"]): r for r in rows}
    total = d[("home", "srbd_lin_zoh50")]
    nl = d[("home", "srbd_nl")]
    cont = d[("home", "srbd_lin_cont")]
    z2 = d[("home", "srbd_lin_zoh2ms")]
    urdf = d[("home", "srbd_nl_urdf_mass")]
    settled = d[("settled", "srbd_lin_zoh50")]
    drift_pred = 0.5 * (9.81 * (pu.mass - pm.mass) / pu.mass) * args.duration ** 2

    print("\n=== 误差拆解（home 起点）===")
    print(f"总误差（lin_zoh50 vs mj）      : pos {total['pos_rmse_m']*100:.2f} cm, att {total['att_rmse_deg']:.2f}°")
    print(f"  采样率效应（zoh50 vs zoh2ms）: pos {abs(total['pos_rmse_m']-z2['pos_rmse_m'])*100:.2f} cm, "
          f"att {abs(total['att_rmse_deg']-z2['att_rmse_deg']):.2f}°")
    print(f"  离散实现（zoh2ms vs 连续）   : pos {abs(z2['pos_rmse_m']-cont['pos_rmse_m'])*1000:.2f} mm, "
          f"att {abs(z2['att_rmse_deg']-cont['att_rmse_deg']):.2f}°")
    print(f"  线性化+模型（连续 vs mj）    : pos {cont['pos_rmse_m']*100:.2f} cm, att {cont['att_rmse_deg']:.2f}°")
    print(f"  纯模型偏差（nl vs mj）       : pos {nl['pos_rmse_m']*100:.2f} cm, att {nl['att_rmse_deg']:.2f}°")
    print(f"  质量账面（nl_urdf vs mj）    : pos {urdf['pos_rmse_m']*100:.2f} cm（理论漂移 {drift_pred*100:.2f} cm）")
    print(f"稳态起点对照（zoh50, settled） : pos {settled['pos_rmse_m']*100:.2f} cm, att {settled['att_rmse_deg']:.2f}°")

    print(f"\n真值位移幅度 |Δp| = {np.linalg.norm(truth['p'][-1]-truth['p'][0])*100:.2f} cm，"
          f"姿态 {np.degrees(np.linalg.norm(truth['th'][-1])):.2f}°（扰动信号强度参考）")

    ok_nl = nl["pos_rmse_m"] < 0.05 and nl["att_rmse_deg"] < 5.0
    ok_cont = cont["pos_rmse_m"] < 0.05 and cont["att_rmse_deg"] < 5.0
    ok_z50 = total["pos_rmse_m"] < 0.05 and total["att_rmse_deg"] < 5.0
    print("\n验收（主指标 pos<5 cm 且 att<5°）：")
    print(f"  srbd_nl       : {'PASS' if ok_nl else 'FAIL'}")
    print(f"  srbd_lin_cont : {'PASS' if ok_cont else 'FAIL'}")
    print(f"  srbd_lin_zoh50: {'PASS' if ok_z50 else 'FAIL'}   <- 主口径")
    print(f"CSV : {metrics_csv}\n      {series_csv}\nPNG : {args.logdir / 'srbd_validation.png'}")
    return 0 if (ok_nl and ok_cont and ok_z50) else 1


if __name__ == "__main__":
    raise SystemExit(main())
