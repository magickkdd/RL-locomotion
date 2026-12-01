#!/usr/bin/env python3
"""M0 闸门实验：MuJoCo 中 PD 力矩控制让 Go2 站立。

闸门判据（唯一）：
    站立 5 s，且取 t >= 1 s 的稳定段逐采样判定：
      - 机身 roll/pitch < 15 deg
      - 四足接触法向力均 > 1 N
      - 机身高度未塌陷（z > 0.15 m）

接口约定（项目纪律）：
    --duration  走 CLI
    kp / kd / 目标关节角  走环境变量 KP / KD / STAND_Q

链路验证目标：读状态 -> 算力矩 -> 写执行器 -> 接触稳定。
本脚本不属于 WBC/MPC，只验证力控链路本身。

用法：
    python scripts/00_pd_stand.py --duration 5
    KP=30 KD=1.0 STAND_Q=0,0.9,-1.8 python scripts/00_pd_stand.py
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "assets/go2/mjcf/scene.xml"
DEFAULT_LOGDIR = ROOT / "logs"

LEG_JOINTS = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]
FOOT_BODIES = {"FR_foot": "FR", "FL_foot": "FL", "RR_foot": "RR", "RL_foot": "RL"}
SIDES = ["FR", "FL", "RR", "RL"]  # 同时是 menagerie go2 足端 geom 的名字


def quat_to_roll_pitch(w: float, x: float, y: float, z: float) -> tuple[float, float]:
    """wxyz 四元数 -> (roll, pitch)，单位 rad。"""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)
    return roll, pitch


def parse_stand_q(default: list[float]) -> list[float]:
    raw = os.environ.get("STAND_Q", "").strip()
    if not raw:
        return default
    vals = [float(v) for v in raw.replace(" ", "").split(",")]
    if len(vals) == 3:  # 允许只给单腿 3 个关节角，四腿复制
        vals = vals * 4
    if len(vals) != 12:
        raise SystemExit(f"STAND_Q 需要 3 或 12 个数，实际 {len(vals)}")
    return vals


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=5.0, help="仿真时长 [s]")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--logdir", type=Path, default=DEFAULT_LOGDIR)
    ap.add_argument("--hz", type=float, default=500.0, help="记录频率 [Hz]")
    ap.add_argument("--height", type=float, default=0.27, help="初始机身高度 [m]（menagerie home 关键帧为 0.27）")
    args = ap.parse_args()

    import mujoco

    if not args.model.exists():
        print(f"ERROR: 找不到模型 {args.model}\n先运行: bash env/setup_assets.sh", file=sys.stderr)
        return 2

    kp = float(os.environ.get("KP", "45.0"))
    kd = float(os.environ.get("KD", "1.0"))
    stand_q = np.array(parse_stand_q([0.0, 0.9, -1.8] * 4))

    m = mujoco.MjModel.from_xml_path(str(args.model))
    d = mujoco.MjData(m)

    # ---- 自检：执行器必须是力矩型，坐标/关节必须完整 -------------------------
    nu = m.nu
    gain = np.asarray(m.actuator_gaintype)
    bias = np.asarray(m.actuator_biastype)
    is_motor = bool(np.all(gain == mujoco.mjtGain.mjGAIN_FIXED)) and bool(
        np.all(bias == mujoco.mjtBias.mjBIAS_NONE)
    )
    print(f"model      : {args.model}")
    print(f"nq={m.nq} nv={m.nv} nu={nu} timestep={m.opt.timestep}")
    print(f"mass       : {m.body_subtreemass[1]:.3f} kg")
    print(f"actuators  : gain={gain.tolist()[:3]}... bias={bias.tolist()[:3]}... torque_mode={is_motor}")
    if nu != 12:
        print(f"WARN: 期望 12 个执行器，实际 {nu}", file=sys.stderr)

    jids = {}
    for name in LEG_JOINTS:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            print(f"ERROR: 找不到关节 {name}，模型里没有该命名约定", file=sys.stderr)
            return 2
        jids[name] = jid
    qadr = np.array([m.jnt_qposadr[jids[n]] for n in LEG_JOINTS])
    vadr = np.array([m.jnt_dofadr[jids[n]] for n in LEG_JOINTS])

    # 执行器 <-> 关节映射（按 actuator_trnid 的关节 id）
    trn_joint = np.asarray(m.actuator_trnid)[:, 0]
    act_of_joint = {}
    for a in range(nu):
        act_of_joint[int(trn_joint[a])] = a
    aidx = np.array([act_of_joint.get(jids[n], -1) for n in LEG_JOINTS])
    if np.any(aidx < 0):
        print(f"ERROR: 有腿关节没有对应执行器: {aidx}", file=sys.stderr)
        return 2

    ctrl_lo = np.asarray(m.actuator_ctrlrange)[aidx, 0]
    ctrl_hi = np.asarray(m.actuator_ctrlrange)[aidx, 1]

    # 足端识别：menagerie go2 的足端 geom 直接以 FL/FR/RL/RR 命名（class="foot"）；
    # 若模型命名不同，再退回按 body 名 <SIDE>_foot 匹配。
    foot_ref: dict[str, tuple[str, int]] = {}
    for side in SIDES:
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, side)
        if gid >= 0:
            foot_ref[side] = ("geom", gid)
            continue
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_foot")
        if bid >= 0:
            foot_ref[side] = ("body", bid)
        else:
            print(f"WARN: 无法识别 {side} 足端（geom/body 都找不到），该腿接触力记为 0",
                  file=sys.stderr)
    print("feet       : " + ", ".join(f"{s}={kind}:{i}" for s, (kind, i) in foot_ref.items()))

    def foot_side_of_contact(c) -> str | None:
        for side, (kind, idx) in foot_ref.items():
            if kind == "geom":
                if c.geom1 == idx or c.geom2 == idx:
                    return side
            else:
                if int(m.geom_bodyid[c.geom1]) == idx or int(m.geom_bodyid[c.geom2]) == idx:
                    return side
        return None

    # ---- 初始状态 -----------------------------------------------------------
    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = [0.0, 0.0, args.height]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[qadr] = stand_q
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    dt = m.opt.timestep
    n_steps = int(round(args.duration / dt))
    rec_every = max(1, int(round(1.0 / (args.hz * dt))))

    args.logdir.mkdir(parents=True, exist_ok=True)
    out = args.logdir / "pd_stand.csv"
    rows: list[list[float]] = []
    res = np.zeros(6)

    for step in range(n_steps):
        q = d.qpos[qadr]
        qd = d.qvel[vadr]
        tau = kp * (stand_q - q) - kd * qd
        tau = np.clip(tau, ctrl_lo, ctrl_hi)
        d.ctrl[aidx] = tau
        mujoco.mj_step(m, d)

        if step % rec_every == 0:
            t = (step + 1) * dt
            roll, pitch = quat_to_roll_pitch(*d.qpos[3:7])
            z = d.qpos[2]
            forces = {s: 0.0 for s in SIDES}
            for i in range(d.ncon):
                c = d.contact[i]
                side = foot_side_of_contact(c)
                if side is not None:
                    mujoco.mj_contactForce(m, d, i, res)
                    forces[side] += abs(float(res[0]))
            rows.append([
                t, z, math.degrees(roll), math.degrees(pitch),
                forces["FR"], forces["FL"], forces["RR"], forces["RL"],
                float(np.abs(tau).max()), float(np.abs(stand_q - q).max()),
            ])

    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "z", "roll_deg", "pitch_deg", "FR_N", "FL_N", "RR_N", "RL_N", "tau_max", "qerr_max"])
        w.writerows(rows)

    arr = np.asarray(rows, dtype=float)
    t = arr[:, 0]
    stable = t >= 1.0
    seg = arr[stable]
    if seg.size == 0:
        print("ERROR: 稳定段为空（duration 太短）", file=sys.stderr)
        return 2

    max_tilt = float(np.max(np.abs(seg[:, 2:4])))
    min_foot = float(np.min(seg[:, 4:8]))
    min_foot_each = {SIDES[i]: float(seg[:, 4 + i].min()) for i in range(4)}
    z_end = float(seg[-1, 1])
    z_min = float(seg[:, 1].min())
    reached = float(t[-1])

    covered_5s = reached >= 5.0 - 1e-9
    ok = covered_5s and max_tilt < 15.0 and min_foot > 1.0 and z_min > 0.15

    print("\n===== PD 站立闸门 =====")
    print(f"仿真时长        : {reached:.3f} s (要求 >= 5 s: {covered_5s})")
    print(f"稳定段 t>=1s    : max|roll,pitch| = {max_tilt:.2f} deg (要求 < 15)")
    print(f"四足接触力最小  : {min_foot:.2f} N (要求 > 1)  每足: " +
          ", ".join(f"{k}={v:.2f}" for k, v in min_foot_each.items()))
    print(f"机身高度        : z_end={z_end:.3f} m, z_min={z_min:.3f} m (要求 > 0.15)")
    print(f"p/k 控制参数    : kp={kp} kd={kd}  STAND_Q={np.round(stand_q, 3).tolist()}")
    print(f"CSV             : {out}")
    print(f"RESULT          : {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
