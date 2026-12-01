#!/usr/bin/env python3
"""M3 可视化：WBC 站立 10 s + 零力矩瘫倒 2 s，产出 GIF + 首帧 PNG。

渲染后端：MUJOCO_GL=osmesa（conda-forge mesalib，WSL 无 sudo 下最稳）。
备选：MUJOCO_GL=egl（本机实测也可用）。
兜底（若两者都失败）：改用 Pinocchio FK + matplotlib 3D 画连杆骨架（本脚本未启用）。

用法：python scripts/05_media_m3.py [--width 640 --height 480 --fps 30]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# 必须在 import mujoco 之前设置
os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np  # noqa: E402
import imageio.v2 as imageio  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mujoco  # noqa: E402
from importlib import import_module  # noqa: E402

_m3 = import_module("03_stand_wbc")
StandSim = _m3.StandSim
MJCF = _m3.MJCF

from rl_locomotion.wbc import Wbc, WbcConfig, plant_params_from_mjcf  # noqa: E402


def make_camera(lookat: np.ndarray) -> "mujoco.MjvCamera":
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 135.0        # 斜 45° 方位
    cam.elevation = -32.0      # 俯视 32°，能看清四足与地面接触
    cam.distance = 1.25
    cam.lookat[:] = lookat
    return cam


def save_gif(frames, path: Path, fps: float, max_bytes: int = 8 * 1024 * 1024) -> tuple[float, tuple]:
    """在 8 MB 预算内选最高画质：先降采样帧率，再降分辨率。

    GIF 对写实渲染的压缩率很差（640×480×300 帧 ≈ 20 MB），
    阶梯为 (分辨率比例, 帧抽样步长)：先保分辨率，再保帧率。
    """
    from PIL import Image

    frames = list(frames)
    h, w = frames[0].shape[:2]
    ladder = [(1.0, 1), (1.0, 2), (0.8, 1), (0.8, 2), (0.8, 3),
              (0.75, 2), (0.75, 3), (0.6, 3)]
    last = None
    for scale, step in ladder:
        fs = frames
        if scale != 1.0:
            fs = [np.asarray(Image.fromarray(f).resize((int(w * scale), int(h * scale)),
                                                      resample=Image.BILINEAR)) for f in frames]
        sub = fs[::step]
        f_eff = fps / step
        imageio.mimsave(path, sub, fps=f_eff, loop=0, palettesize=64, subrectangles=True)
        last = (f_eff, (fs[0].shape[1], fs[0].shape[0]))
        if path.stat().st_size <= max_bytes:
            return last
    return last


def save_mp4(frames, path: Path, fps: float) -> float:
    imageio.mimsave(path, frames, fps=fps, macro_block_size=1, quality=7)
    return path.stat().st_size / 1e6


def render_run(sim, wbc, plant, q_stand, p_des, R_des, duration: float, fps: float,
               renderer, q_stand_mj, collapse: bool = False):
    mujoco.mj_resetData(sim.model, sim.data)
    sim.data.qpos[:] = q_stand_mj
    sim.data.qvel[:] = 0.0
    mujoco.mj_forward(sim.model, sim.data)

    n = int(round(duration / sim.dt))
    every = max(1, int(round(1.0 / (fps * sim.dt))))
    frames = []
    tau = np.zeros(12)
    for k in range(n):
        t = k * sim.dt
        if collapse:
            tau = np.zeros(12)
            sim.step(tau)
        else:
            if k % 2 == 0:                      # WBC 500 Hz
                q, v = sim.pin_state()
                out = wbc.compute(q, v, p_des, R_des, q_stand[sim.robot.leg_q_indices])
                tau = np.clip(out.tau, plant.tau_min, plant.tau_max)
            sim.step(tau)

        if k % every == 0:
            com = sim.com()
            cam = make_camera(np.array([com[0], com[1], 0.13]))
            renderer.update_scene(sim.data, camera=cam)
            frames.append(renderer.render().copy())
    return frames


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--stand-seconds", type=float, default=10.0)
    ap.add_argument("--collapse-seconds", type=float, default=2.0)
    ap.add_argument("--outdir", type=Path, default=ROOT / "docs/media")
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    robot = _m3.Go2Model()
    plant = plant_params_from_mjcf(MJCF, robot)
    sim = StandSim(MJCF, 0.001, robot)

    # 站姿（M3 同款：PD 稳态 3 s 后记录）
    sim.settle(3.0, 45.0, 1.0)
    q_stand, _ = sim.pin_state()
    q_stand_mj = sim.data.qpos.copy()
    com_ref = sim.com()
    R_ref = np.array(sim.data.xmat[sim.base]).reshape(3, 3).copy()
    wbc = Wbc(robot, plant, WbcConfig())

    renderer = mujoco.Renderer(sim.model, height=args.height, width=args.width)
    # 关阴影/反射/雾：写实画面压不进 GIF，且不影响“能看到四足触地”这个目的
    for flag in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION,
                 mujoco.mjtRndFlag.mjRND_HAZE):
        renderer.scene.flags[flag] = 0
    print(f"backend = {os.environ.get('MUJOCO_GL')}, size = {args.width}x{args.height}, fps = {args.fps}")

    # --- 站立 10 s ---
    frames = render_run(sim, wbc, plant, q_stand, com_ref, R_ref,
                        args.stand_seconds, args.fps, renderer, q_stand_mj, False)
    gif_stand = args.outdir / "m3_stand.gif"
    fps_out, size = save_gif(frames, gif_stand, args.fps)
    imageio.imwrite(args.outdir / "m3_stand.png", frames[0])
    mb_mp4 = save_mp4(frames, args.outdir / "m3_stand.mp4", args.fps)
    print(f"m3_stand.gif: {len(frames)} 帧 -> {gif_stand.stat().st_size/1e6:.2f} MB, "
          f"实际 {fps_out:g} fps @ {size[0]}x{size[1]}  |  m3_stand.mp4 {mb_mp4:.2f} MB @ {args.fps:g} fps")

    # --- 零力矩瘫倒 2 s ---
    frames = render_run(sim, wbc, plant, q_stand, com_ref, R_ref,
                        args.collapse_seconds, args.fps, renderer, q_stand_mj, True)
    gif_drop = args.outdir / "m3_collapse.gif"
    fps_out2, size2 = save_gif(frames, gif_drop, args.fps)
    mb_mp4b = save_mp4(frames, args.outdir / "m3_collapse.mp4", args.fps)
    print(f"m3_collapse.gif: {len(frames)} 帧 -> {gif_drop.stat().st_size/1e6:.2f} MB, "
          f"实际 {fps_out2:g} fps @ {size2[0]}x{size2[1]}  |  m3_collapse.mp4 {mb_mp4b:.2f} MB")

    renderer.close()
    print("RESULT ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
