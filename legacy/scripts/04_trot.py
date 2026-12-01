#!/usr/bin/env python3
"""M4：trot 闭环（Step1 原地踏步 20 s → Step2 1 m/s 30 s）。

架构：gait(FSM) → MPC(50 Hz, SRBD) → WBC(500 Hz, 支撑腿硬接触 + 摆动腿笛卡尔 PD) → τ
站姿/参考：M3 的 PD 稳态站姿（CoM、R_base、q_stand），全程固定。

验收（Step2）：base z>0.15 m 不摔、|roll|,|pitch|<15°、平均前进速度 |v−1.0|<0.15 m/s。
降级线：0.3 m/s 持续 10 s。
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
sys.path.insert(0, str(ROOT / "scripts"))

import mujoco  # noqa: E402
import pinocchio as pin  # noqa: E402

from rl_locomotion.controller import ControllerConfig, TrotController  # noqa: E402
from rl_locomotion.gait import GaitConfig, TrotGait  # noqa: E402
from rl_locomotion.mpc import MpcConfig, SrbdMpc  # noqa: E402
from rl_locomotion.simplified import srbd_params_from_mjcf  # noqa: E402
from rl_locomotion.wbc import Wbc, WbcConfig, plant_params_from_mjcf  # noqa: E402

from importlib import import_module  # noqa: E402
_m3 = import_module("03_stand_wbc")
StandSim = _m3.StandSim
MJCF = _m3.MJCF

from rl_locomotion.model import SIDES  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step1", type=float, default=20.0)
    ap.add_argument("--step2", type=float, default=30.0)
    ap.add_argument("--sim-dt", type=float, default=0.001)
    ap.add_argument("--period", type=float, default=0.40)
    ap.add_argument("--duty", type=float, default=0.55)
    ap.add_argument("--logdir", type=Path, default=ROOT / "logs")
    args = ap.parse_args()
    args.logdir.mkdir(parents=True, exist_ok=True)

    robot = _m3.Go2Model()
    plant = plant_params_from_mjcf(MJCF, robot)
    sim = StandSim(MJCF, args.sim_dt, robot)

    # --- 固定站姿 ---
    sim.settle(3.0, 45.0, 1.0)
    q_stand, _ = sim.pin_state()
    q_stand_mj = sim.data.qpos.copy()
    com_ref = sim.com()
    R_ref = np.array(sim.data.xmat[sim.base]).reshape(3, 3).copy()
    z0 = sim.data.qpos[2]
    print(f"站姿: com={com_ref.round(4)} z0={z0:.4f}")

    params = srbd_params_from_mjcf(MJCF)
    gait = TrotGait(GaitConfig(period=args.period, duty=args.duty))
    mpc = SrbdMpc(params, MpcConfig())
    wbc = Wbc(robot, plant, WbcConfig())
    ctrl = TrotController(robot, wbc, mpc, gait, q_stand, com_ref, R_ref,
                          ControllerConfig(v_cmd=0.0))
    ctrl._q_stand_mj = q_stand_mj

    def run(duration: float, v_cmd: float, tag: str):
        mujoco.mj_resetData(sim.model, sim.data)
        sim.data.qpos[:] = q_stand_mj
        sim.data.qvel[:] = 0.0
        mujoco.mj_forward(sim.model, sim.data)
        ctrl.cfg.v_cmd = v_cmd
        ctrl._prev_stance = np.ones(4, dtype=bool)
        ctrl._plan_t = -1e9
        wbc._solver = None                      # 每次跑重置热启动

        n = int(round(duration / sim.dt))
        wbc_every = int(round(0.002 / sim.dt))
        rec = int(round(0.01 / sim.dt))
        rows = []
        tau = np.zeros(12)
        mpc_ms, wbc_ms, infeas = [], [], 0
        x0 = sim.data.qpos[0]
        y0 = sim.data.qpos[1]
        for k in range(n):
            t = k * sim.dt
            if k % wbc_every == 0:
                q, v = sim.pin_state()
                com = sim.com()
                R = np.array(sim.data.xmat[sim.base]).reshape(3, 3)
                vcom = sim.com_vel_world()
                tau_raw, info = ctrl.update(t, q, v, com, R, vcom)
                tau = np.clip(tau_raw, plant.tau_min, plant.tau_max)
                mpc_ms.append(info.mpc_ms)
                wbc_ms.append(info.wbc_ms)
                if info.wbc_status != "ok":
                    infeas += 1
            sim.step(tau)
            if k % rec == 0:
                com = sim.com()
                rpy = sim.rpy()
                rows.append([t, sim.data.qpos[2], com[0], com[1], com[2],
                             np.degrees(rpy[0]), np.degrees(rpy[1]),
                             float(np.abs(tau).max()), float(info.stance.sum())])
        arr = np.array(rows)
        return arr, np.array(mpc_ms), np.array(wbc_ms), infeas, x0, y0

    results = {}
    for tag, dur, vc in (("step1", args.step1, 0.0), ("step2", args.step2, 1.0)):
        t0 = time.perf_counter()
        arr, mms, wms, infeas, x0, y0 = run(dur, vc, tag)
        wall = time.perf_counter() - t0
        results[tag] = dict(arr=arr, mpc=mms, wbc=wms, infeas=infeas, x0=x0, y0=y0, wall=wall)
        print(f"[{tag}] {dur:.0f}s 完成，墙钟 {wall:.1f}s，不可行 {infeas}")

    # --- CSV ---
    with (args.logdir / "trot_series.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "t", "base_z", "com_x", "com_y", "com_z", "roll", "pitch", "tau_max", "n_stance"])
        for tag, r in results.items():
            for row in r["arr"]:
                w.writerow([tag, *row])

    mrows = []
    for tag, r in results.items():
        arr = r["arr"]
        t = arr[:, 0]
        stable = t >= 2.0
        seg = arr[stable]
        # 前进速度：x 位移 / 时间（0.5 s 后到结束）
        mask = t >= 0.5
        v_mean = (arr[mask, 2][-1] - arr[mask, 2][0]) / (t[mask][-1] - t[mask][0])
        mrows.append({
            "run": tag,
            "z_min": float(seg[:, 1].min()),
            "tilt_max_deg": float(np.max(np.abs(seg[:, 5:7]))),
            "v_mean": float(v_mean),
            "com_x_end": float(arr[-1, 2]),
            "tau_peak": float(seg[:, 7].max()),
            "mpc_mean_ms": float(r["mpc"][r["mpc"] > 0].mean()) if np.any(r["mpc"] > 0) else 0.0,
            "mpc_p99_ms": float(np.percentile(r["mpc"][r["mpc"] > 0], 99)) if np.any(r["mpc"] > 0) else 0.0,
            "mpc_max_ms": float(r["mpc"].max()),
            "wbc_mean_ms": float(r["wbc"].mean()),
            "wbc_p99_ms": float(np.percentile(r["wbc"], 99)),
            "infeasible": int(r["infeas"]),
            "fallen": bool(seg[:, 1].min() < 0.15),
        })
    with (args.logdir / "trot_metrics.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(mrows[0].keys()))
        w.writeheader()
        w.writerows(mrows)

    print("\n=== 指标（稳定段 t>=2 s）===")
    print(f"{'run':<7} {'z_min':>6} {'tilt':>6} {'v_mean':>7} {'tau':>6} "
          f"{'MPC mean/p99max':>22} {'WBC p99':>8} {'infeas':>6} {'fallen':>7}")
    for m in mrows:
        print(f"{m['run']:<7} {m['z_min']:>6.3f} {m['tilt_max_deg']:>6.1f} {m['v_mean']:>7.2f} "
              f"{m['tau_peak']:>6.1f} {m['mpc_mean_ms']:>7.1f}/{m['mpc_p99_ms']:>5.1f}/{m['mpc_max_ms']:>5.1f} "
              f"{m['wbc_p99_ms']:>8.2f} {m['infeasible']:>6} {str(m['fallen']):>7}")

    s1 = [m for m in mrows if m["run"] == "step1"][0]
    s2 = [m for m in mrows if m["run"] == "step2"][0]
    ok1 = (not s1["fallen"]) and s1["tilt_max_deg"] < 15.0
    ok2 = (not s2["fallen"]) and s2["tilt_max_deg"] < 15.0 and abs(s2["v_mean"] - 1.0) < 0.15
    print(f"\nStep1（原地 trot 20 s）：{'PASS' if ok1 else 'FAIL'}")
    print(f"Step2（1 m/s 30 s）：{'PASS' if ok2 else 'FAIL'}"
          f"（v_mean={s2['v_mean']:.2f}, |Δ|= {abs(s2['v_mean']-1.0):.2f}）")
    print(f"MPC p99 {s2['mpc_p99_ms']:.1f} ms（要求 <20，目标 <5）；WBC p99 {s2['wbc_p99_ms']:.2f} ms")
    print(f"CSV: {args.logdir/'trot_series.csv'}, {args.logdir/'trot_metrics.csv'}")
    return 0 if (ok1 and ok2) else 1


if __name__ == "__main__":
    raise SystemExit(main())
