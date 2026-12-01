#!/usr/bin/env python3
"""地形能力边界测量：同一 Fsm/Min 控制器，7 档地形各跑 20 s（只改地形）。"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
RUNNER = ROOT / "scripts/run_mujoco.py"
MEDIA = ROOT / "docs/media"
LOGS = ROOT / "logs"

CASES = [
    # tag,          mode, terrain,  amp,  video
    ("T0_flat",     "Fsm", "flat",   0.00, True),
    ("T1_rough2",   "Fsm", "rough",  0.02, True),
    ("T2_rough5",   "Fsm", "rough",  0.05, True),
    ("T3_rough10",  "Fsm", "rough",  0.10, True),
    ("T4_stairs5",  "Fsm", "stairs", 0.05, True),
    ("T5_stairs10", "Fsm", "stairs", 0.10, True),
    ("T6_min_rough5", "Min", "rough", 0.05, False),
]
VIDEO_NAME = {"T0_flat": "flat", "T1_rough2": "rough2", "T2_rough5": "rough5",
              "T3_rough10": "rough10", "T4_stairs5": "stairs5", "T5_stairs10": "stairs10"}


def run_case(tag, mode, terrain, amp, video):
    LOGS.mkdir(parents=True, exist_ok=True)
    csv_path = LOGS / "terrain" / f"{tag}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(RUNNER), "--mode", mode, "--terrain", terrain, "--amp", str(amp),
           "--seed", "7", "--vx", "0.5", "--duration", "20",
           "--settle", "0.0" if terrain == "flat" else "1.0",
           "--csv", str(csv_path)]
    if video:
        out = MEDIA / f"terrain_{VIDEO_NAME[tag]}.mp4"
        cmd += ["--record", str(out), "--video-start", "2", "--video-duration", "8",
                "--cam-elev", "-15", "--cam-dist", "2.6", "--ruler", "--shadows"]
    env = dict(os.environ, MUJOCO_GL="osmesa")
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("SUMMARY ")]
    if not line:
        print(p.stdout[-2000:], p.stderr[-2000:])
        raise SystemExit(f"{tag} 失败")
    return json.loads(line[-1][len("SUMMARY "):])


def main() -> int:
    results = []
    for tag, mode, terrain, amp, video in CASES:
        r = run_case(tag, mode, terrain, amp, video)
        r["tag"] = tag
        results.append(r)
        print(f"{tag:<16} vx={r['vx_mean']:.3f} dist={r['distance_m']:5.2f}m "
              f"fall@{r['fall_time_s']:5.1f}s tilt={r['tilt_max_deg']:5.1f}° "
              f"contact={r['contact_rate']*100:3.0f}% foot_max={r['foot_max_z']:.3f} "
              f"tau={r['tau_peak']:.1f}")

    fields = ["tag", "mode", "terrain", "amp", "vx_mean", "distance_m", "fall_time_s",
              "fallen", "tilt_max_deg", "contact_rate", "foot_max_z", "tau_peak", "z_min"]
    out = LOGS / "terrain_boundary_summary.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    print(f"\nsummary: {out}")
    (LOGS / "terrain_boundary_summary.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
