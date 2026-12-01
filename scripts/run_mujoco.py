#!/usr/bin/env python3
"""本地 MuJoCo 运行上游 MPC/FSM 控制器（Fsm / Min / Policy），支持平地与地形。

用法：
  python scripts/run_mujoco.py --mode Fsm --vx 0.5 --duration 20
  python scripts/run_mujoco.py --mode Fsm --terrain rough --amp 0.05 --duration 20 --csv logs/t.csv
  python scripts/run_mujoco.py --mode Fsm --terrain stairs --amp 0.10 --record docs/media/x.mp4
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "osmesa")

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from MPC_Controller.Parameters import Parameters  # noqa: E402
from MPC_Controller.utils import FSM_OperatingMode, FSM_StateName  # noqa: E402
from MPC_Controller.common.Quadruped import RobotType  # noqa: E402
from MPC_Controller.robot_runner.RobotRunnerFSM import RobotRunnerFSM  # noqa: E402
from MPC_Controller.robot_runner.RobotRunnerMin import RobotRunnerMin  # noqa: E402
from RL_Environment.mujoco_bridge import Go2MuJoCo  # noqa: E402

Parameters.bridge_MPC_to_RL = True
Parameters.control_mode = FSM_StateName.LOCOMOTION
Parameters.operatingMode = FSM_OperatingMode.TEST
Parameters.FSM_check_safety = False

FALL_Z = 0.15
FALL_TILT_DEG = 60.0


def make_runner(mode: str, ckpt: str | None):
    if mode == "Fsm":
        r = RobotRunnerFSM()
    elif mode == "Min":
        r = RobotRunnerMin()
    elif mode == "Policy":
        ckpt_path = Path(ckpt) if ckpt else ROOT / "checkpoints" / "Go2.pth"
        if not ckpt_path.exists():
            raise SystemExit(
                f"[Policy] 缺少权重: {ckpt_path}\n"
                "先按 README 的两段式流程在云端训练并导出 ckpt，再放到 checkpoints/Go2.pth",
            )
        from MPC_Controller.robot_runner.RobotRunnerPolicy import RobotRunnerPolicy
        r = RobotRunnerPolicy()
    else:
        raise ValueError(mode)
    r.init(RobotType.GO2)
    r.reset()
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="Fsm", choices=["Fsm", "Min", "Policy"])
    ap.add_argument("--vx", type=float, default=0.5)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--settle", type=float, default=0.0, help="开始计时前的稳定时间 [s]")
    ap.add_argument("--terrain", default=os.environ.get("TERRAIN", "flat"),
                    choices=["flat", "rough", "stairs"])
    ap.add_argument("--amp", type=float, default=float(os.environ.get("TERRAIN_AMP", "0.0")))
    ap.add_argument("--seed", type=int, default=int(os.environ.get("TERRAIN_SEED", "0")))
    ap.add_argument("--ruler", action="store_true", default=os.environ.get("TERRAIN_RULER", "0") == "1")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--record", default=None)
    ap.add_argument("--video-start", type=float, default=2.0)
    ap.add_argument("--video-duration", type=float, default=8.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--cam-elev", type=float, default=-32.0)
    ap.add_argument("--cam-dist", type=float, default=1.35)
    ap.add_argument("--shadows", action="store_true", help="保留阴影（地形视频需要）")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    sim = Go2MuJoCo(terrain=args.terrain, amp=args.amp, seed=args.seed, ruler=args.ruler)
    runner = make_runner(args.mode, args.checkpoint)
    commands = np.array([args.vx, args.vy, args.wz], dtype=float)

    ctrl_dt = float(Parameters.controller_dt)
    substeps = max(1, int(round(ctrl_dt / sim.dt)))
    n_settle = int(round(args.settle / ctrl_dt))
    n_ctrl = int(round(args.duration / ctrl_dt))
    render_every = max(1, int(round(1.0 / (args.fps * ctrl_dt))))

    renderer = None
    if args.record:
        import mujoco
        renderer = mujoco.Renderer(sim.model, height=args.height, width=args.width)
        # 默认关阴影/反射/雾（压 GIF 体积）；地形视频需要阴影来显示起伏
        flags = [mujoco.mjtRndFlag.mjRND_REFLECTION, mujoco.mjtRndFlag.mjRND_HAZE]
        if not args.shadows:
            flags.append(mujoco.mjtRndFlag.mjRND_SHADOW)
        for flag in flags:
            renderer.scene.flags[flag] = 0
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth, cam.elevation, cam.distance = 135.0, args.cam_elev, args.cam_dist

    def control_step() -> tuple[np.ndarray, np.ndarray]:
        dof, body = sim.states()
        tau = runner.run(dof, body, commands)
        sim.apply(tau)
        for _ in range(substeps):
            sim.step()
        return np.asarray(tau), dof

    # --- 稳定阶段（地形出生时悬空，先落地）---
    for _ in range(n_settle):
        control_step()

    t_start = time.perf_counter()
    rows = []
    frames = []
    p0 = sim.com().copy()
    fall_time = args.duration
    fallen = False

    for k in range(n_ctrl):
        t = k * ctrl_dt
        tau, _ = control_step()
        com = sim.com()
        rpy = sim.base_rpy()
        z = float(sim.data.qpos[2])
        cf = sim.contact_forces()
        feet_z = sim.foot_positions()[:, 2]

        roll_deg, pitch_deg = np.degrees(rpy[0]), np.degrees(rpy[1])
        is_fall = (z < FALL_Z) or (abs(roll_deg) > FALL_TILT_DEG) or (abs(pitch_deg) > FALL_TILT_DEG)
        if is_fall and not fallen:
            fallen = True
            fall_time = t

        rows.append([t, z, com[0], com[1], roll_deg, pitch_deg,
                     int(cf[0] > 1.0), int(cf[1] > 1.0), int(cf[2] > 1.0), int(cf[3] > 1.0),
                     float(feet_z.max()), float(np.abs(tau).max())])

        if renderer is not None and args.video_start <= t < args.video_start + args.video_duration:
            if k % render_every == 0:
                cam.lookat[:] = [com[0], com[1], 0.10]
                renderer.update_scene(sim.data, camera=cam)
                frames.append(renderer.render().copy())

    wall = time.perf_counter() - t_start
    arr = np.array(rows)
    t = arr[:, 0]
    dist = float(arr[-1, 2] - p0[0])
    res = {
        "mode": args.mode,
        "terrain": args.terrain,
        "amp": args.amp,
        "seed": args.seed,
        "vx_cmd": args.vx,
        "vx_mean": dist / max(args.duration, 1e-9),
        "distance_m": dist,
        "fall_time_s": float(fall_time) if fallen else args.duration,
        "fallen": bool(fallen),
        "z_min": float(arr[:, 1].min()),
        "tilt_max_deg": float(np.max(np.abs(arr[:, 4:6]))),
        "contact_rate": float(np.mean(arr[:, 6:10].sum(axis=1) == 4)),
        "foot_max_z": float(arr[:, 10].max()),
        "tau_peak": float(arr[:, 11].max()),
        "wall_s": wall,
    }

    print(f"[{args.mode}/{args.terrain} amp={args.amp:.2f}] vx={res['vx_mean']:.3f} "
          f"dist={res['distance_m']:.2f}m fall@{res['fall_time_s']:.1f}s "
          f"tilt={res['tilt_max_deg']:.1f}° contact={res['contact_rate']*100:.0f}% "
          f"foot_max={res['foot_max_z']:.3f}m tau={res['tau_peak']:.1f} wall={wall:.1f}s")
    print("SUMMARY " + json.dumps(res))

    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "base_z", "com_x", "com_y", "roll", "pitch",
                        "c_FL", "c_FR", "c_RL", "c_RR", "foot_max_z", "tau_absmax"])
            w.writerows(rows)

    if args.record and frames:
        import imageio.v2 as imageio
        out = Path(args.record)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix == ".gif":
            imageio.mimsave(out, frames, fps=args.fps, loop=0, palettesize=64, subrectangles=True)
        else:
            imageio.mimsave(out, frames, fps=args.fps, macro_block_size=1, quality=7)
        print(f"video: {out} ({out.stat().st_size/1e6:.2f} MB, {len(frames)} frames)")
        imageio.imwrite(out.with_suffix(".png"), frames[0])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
