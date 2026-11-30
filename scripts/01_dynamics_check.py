#!/usr/bin/env python3
"""M1 验收台：把「手写动力学 vs Pinocchio oracle」的数值一次性打出来。

通过线（项目计划）：
    FK        绝对误差 < 1e-9 m（同时报相对误差）
    手写 RNEA 相对误差 < 1e-8
    质量矩阵   相对误差 < 1e-8（RNEA 列 vs CRBA）
    ABA       RNEA→ABA 往返绝对误差 < 1e-9
    力分配 QP  锥约束违反 <= 1e-6，力旋量残差（相对）<= 1e-6

用法： python scripts/01_dynamics_check.py [--seeds 5]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rl_locomotion import dynamics_scratch as ds          # noqa: E402
from rl_locomotion.model import SIDES, Go2Model           # noqa: E402
from rl_locomotion.qp import distribute_forces            # noqa: E402


def rel_err(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    robot = Go2Model()
    tree = ds.tree_from_pinocchio(robot.model)
    print("=== 模型 ===")
    print(f"URDF        : {robot.urdf.relative_to(ROOT)}")
    print(f"nq/nv       : {robot.nq}/{robot.nv}   joints={robot.njoints}   tree_nodes={tree.n}")
    print(f"mass        : {robot.mass:.4f} kg")

    fk_abs, fk_rel, rnea_rel, m_rel, aba_abs = [], [], [], [], []
    for seed in range(args.seeds):
        q, v = robot.random_config(seed=seed)
        robot.assert_non_degenerate(q)
        rng = np.random.default_rng(1000 + seed)
        a = rng.normal(0.0, 1.5, robot.nv)

        # --- FK ---
        poses = ds.forward_kinematics(tree, q)
        from pinocchio import forwardKinematics
        forwardKinematics(robot.model, robot.data, q)
        dR = [np.linalg.norm(poses[i][0] - np.array(robot.data.oMi[i].rotation)) for i in range(tree.n)]
        dt = [np.linalg.norm(poses[i][1] - np.array(robot.data.oMi[i].translation)) for i in range(tree.n)]
        fk_abs.append(max(max(dR), max(dt)))
        fk_rel.append(max(dt) / max(np.linalg.norm(robot.home_q()[:3]), 1e-12))

        # --- RNEA ---
        tau_mine = ds.rnea(tree, q, v, a)
        tau_ref = robot.rnea(q, v, a)
        rnea_rel.append(rel_err(tau_mine, tau_ref))

        # --- M 与 ABA ---
        M_mine = ds.mass_matrix_via_rnea(tree, q)
        m_rel.append(rel_err(M_mine, robot.crba(q)))
        aba_abs.append(float(np.max(np.abs(robot.aba(q, v, tau_ref) - a))))

    # --- 力分配 QP ---
    q = robot.home_q()
    feet = robot.foot_positions(q) - robot.com(q)   # 矩参考点 = CoM
    w = np.array([0.0, 0.0, robot.mass * 9.81])
    res = distribute_forces(feet, w, mu=0.6)
    qp_rel = float(np.linalg.norm(res.residual) / np.linalg.norm(w))
    qp_cone = res.cone_violation(0.6)

    rows = [
        ("FK 绝对误差 [m]", f"{max(fk_abs):.3e}", "< 1e-9", max(fk_abs) < 1e-9),
        ("FK 相对误差", f"{max(fk_rel):.3e}", "< 1e-9", max(fk_rel) < 1e-9),
        ("手写 RNEA 相对误差", f"{max(rnea_rel):.3e}", "< 1e-8", max(rnea_rel) < 1e-8),
        ("质量矩阵相对误差", f"{max(m_rel):.3e}", "< 1e-8", max(m_rel) < 1e-8),
        ("ABA↔RNEA 往返 [rad/s²]", f"{max(aba_abs):.3e}", "< 1e-9", max(aba_abs) < 1e-9),
        ("力分配残差（相对）", f"{qp_rel:.3e}", "<= 1e-6", qp_rel <= 1e-6),
        ("摩擦锥违反 [N]", f"{qp_cone:.3e}", "<= 1e-6", qp_cone <= 1e-6),
    ]

    print(f"\n=== 验收（{args.seeds} 个非退化随机构型）===")
    print(f"{'指标':<22} {'实测':>12} {'阈值':>10}  结果")
    for name, val, thr, ok in rows:
        print(f"{name:<22} {val:>12} {thr:>10}  {'PASS' if ok else 'FAIL'}")

    print("\n=== 参考信息 ===")
    print(f"OSQP 力分配耗时: {res.solve_ms:.3f} ms（12 变量 + 20 约束）")
    print(f"支持力分布 [N]: " + ", ".join(
        f"{s}={f[2]:.1f}" for s, f in zip(SIDES, res.forces)))
    print(f"总质量: URDF={robot.mass:.4f} kg（MJCF 见 docs/assets.md 对照）")

    ok = all(r[3] for r in rows)
    print(f"\nRESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
