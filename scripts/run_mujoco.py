#!/usr/bin/env python3
"""本地 MuJoCo 运行上游 MPC/FSM 控制器（Fsm / Min / Policy）。

用法：
  python scripts/run_mujoco.py --mode Fsm --vx 0.5 --duration 20
  python scripts/run_mujoco.py --mode Min --vx 0.5 --duration 20 --record docs/media/min_trot.mp4
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "osmesa")

import argparse
import csv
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

# 等价于上游 Parameters.bridge_MPC_to_RL=True 的类体效果：
# 状态用扁平数组传入，FSM 直接进 LOCOMOTION，跳过安全状态机。
Parameters.bridge_MPC_to_RL = True
Parameters.control_mode = FSM_StateName.LOCOMOTION
Parameters.operatingMode = FSM_OperatingMode.TEST
Parameters.FSM_check_safety = False


def make_runner(mode: str, ckpt: str | None):
    if mode == "Fsm":
        r = RobotRunnerFSM()
    elif mode == "Min":
        r = RobotRunnerMin()
    elif mode == "Policy":
        # Policy 需要云端训练出的权重；本机无 Isaac Gym，WeightPolicy 依赖 torch/isaaacgym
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
    if mode == "Policy":
        r.load_policy(ckpt) if hasattr(r, "load_policy") else None
    r.reset()
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="Fsm", choices=["Fsm", "Min", "Policy"])
    ap.add_argument("--robot", default="Go2")
    ap.add_argument("--vx", type=float, default=0.5)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--record", default=None, help="输出 mp4/gif 路径")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    sim = Go2MuJoCo()
    runner = make_runner(args.mode, args.checkpoint)
    commands = np.array([args.vx, args.vy, args.wz], dtype=float)

    ctrl_dt = float(Parameters.controller_dt)
    substeps = max(1, int(round(ctrl_dt / sim.dt)))
    n_ctrl = int(round(args.duration / ctrl_dt))
    render_every = max(1, int(round(1.0 / (args.fps * ctrl_dt))))

    renderer = None
    if args.record:
        import mujoco
        renderer = mujoco.Renderer(sim.model, height=args.height, width=args.width)
        for flag in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION,
                     mujoco.mjtRndFlag.mjRND_HAZE):
            renderer.scene.flags[flag] = 0
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth, cam.elevation, cam.distance = 135.0, -32.0, 1.35

    rows = []
    frames = []
    p0 = sim.com().copy()
    t_start = time.perf_counter()

    for k in range(n_ctrl):
        t = k * ctrl_dt
        dof, body = sim.states()
        tau = runner.run(dof, body, commands)
        sim.apply(tau)
        for _ in range(substeps):
            sim.step()

        if k % 10 == 0 or k == n_ctrl - 1:
            rpy = sim.base_rpy()
            com = sim.com()
            rows.append([t, sim.data.qpos[2], com[0], com[1],
                         np.degrees(rpy[0]), np.degrees(rpy[1]),
                         float(np.abs(tau).max())])

        if renderer is not None and k % render_every == 0:
            com = sim.com()
            cam.lookat[:] = [com[0], com[1], 0.13]
            renderer.update_scene(sim.data, camera=cam)
            frames.append(renderer.render().copy())

    wall = time.perf_counter() - t_start
    arr = np.array(rows)
    t = arr[:, 0]
    seg = arr[t >= 2.0] if t[-1] > 2.0 else arr
    vx = (arr[-1, 2] - p0[0]) / max(arr[-1, 0], 1e-9)
    res = {
        "mode": args.mode,
        "vx_cmd": args.vx,
        "vx_mean": float(vx),
        "z_min": float(arr[:, 1].min()),
        "tilt_max_deg": float(np.max(np.abs(arr[:, 4:6]))),
        "tau_peak": float(arr[:, 6].max()),
        "fallen": bool(arr[:, 1].min() < 0.15),
        "wall_s": wall,
    }

    print(f"[{args.mode}] vx_cmd={args.vx:.2f}  vx_mean={vx:.3f}  z_min={res['z_min']:.3f}  "
          f"tilt={res['tilt_max_deg']:.1f}°  tau_peak={res['tau_peak']:.1f}  "
          f"fallen={res['fallen']}  wall={wall:.1f}s")

    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "base_z", "com_x", "com_y", "roll", "pitch", "tau_absmax"])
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

    ok = (not res["fallen"]) and res["tilt_max_deg"] < 15.0 and abs(vx - args.vx) < 0.2
    print(f"RESULT {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
