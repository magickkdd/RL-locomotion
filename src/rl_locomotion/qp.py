"""QP 基础设施（M1）：摩擦锥线性化 + 四足力分配。

这一层只解决「给定总力旋量，12 个接触力怎么分」，是 M3 WBC 的雏形：
WBC 只是把同样的 QP 加上动力学等式约束与关节力矩变量。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .spatial import skew

Array = np.ndarray


def friction_cone_rows(mu: float, n_sides: int = 4) -> Array:
    """摩擦锥的内接多面体近似，返回 A (n_sides, 3)，满足 A @ f <= 0。

    约束形如  d_k · [fx, fy] <= mu * cos(pi/n) * fz，
    其中 d_k 是第 k 个边的外法向。n=4 时退化为 |fx|, |fy| <= mu/sqrt(2) * fz。
    """
    if mu <= 0:
        raise ValueError("mu 必须为正")
    A = np.zeros((n_sides, 3))
    for k in range(n_sides):
        ang = 2.0 * np.pi * k / n_sides
        d = np.array([np.cos(ang), np.sin(ang), 0.0])
        A[k, :2] = d[:2]
        A[k, 2] = -mu * np.cos(np.pi / n_sides)
    return A


@dataclass
class ForceDistribution:
    forces: Array          # (n_feet, 3) 世界系
    status: str
    residual: Array        # 6 维力旋量残差
    solve_ms: float
    iterations: int

    def cone_violation(self, mu: float, n_sides: int = 4) -> float:
        A = friction_cone_rows(mu, n_sides)
        return float(max(0.0, np.max(self.forces @ A.T)))


def distribute_forces(
    contact_points: Array,
    total_force: Array,
    total_moment: Array | None = None,
    mu: float = 0.6,
    fz_min: float = 0.5,
    reg: float = 1e-6,
    n_sides: int = 4,
    solver: str = "osqp",
    eps: float = 1e-9,
    max_iter: int = 4000,
) -> ForceDistribution:
    """min ||A f - w||^2 + reg ||f||^2  s.t. 摩擦锥 + fz >= fz_min。

    A f = [sum f_i ; sum p_i × f_i] 为 12 个接触力产生的 6D 力旋量。
    eps/max_iter 只对 osqp 生效：默认 OSQP 的 eps_abs=1e-3 会留下
    ~1e-2 N 的力残差（对 150 N 量级是 0.007%，但对验收断言太松）。
    """
    from qpsolvers import solve_qp
    from scipy import sparse

    P = np.asarray(contact_points, dtype=float)
    n_feet = P.shape[0]
    total_moment = np.zeros(3) if total_moment is None else np.asarray(total_moment, dtype=float)

    A_eq = np.zeros((6, 3 * n_feet))
    for i in range(n_feet):
        A_eq[:3, 3 * i: 3 * i + 3] = np.eye(3)
        A_eq[3:, 3 * i: 3 * i + 3] = skew(P[i])
    w = np.r_[total_force, total_moment]

    H = 2.0 * (A_eq.T @ A_eq + reg * np.eye(3 * n_feet))
    g = -2.0 * A_eq.T @ w

    cone = friction_cone_rows(mu, n_sides)
    G = np.zeros((n_feet * (n_sides + 1), 3 * n_feet))
    h = np.zeros(n_feet * (n_sides + 1))
    for i in range(n_feet):
        r0 = i * (n_sides + 1)
        G[r0: r0 + n_sides, 3 * i: 3 * i + 3] = cone
        h[r0: r0 + n_sides] = 0.0
        G[r0 + n_sides, 3 * i + 2] = -1.0     # -fz <= -fz_min
        h[r0 + n_sides] = -fz_min

    t0 = time.perf_counter()
    kwargs = {"eps_abs": eps, "eps_rel": eps, "max_iter": max_iter, "verbose": False} \
        if solver == "osqp" else {}
    x = solve_qp(sparse.csc_matrix(H), g, sparse.csc_matrix(G), h, solver=solver, **kwargs)
    dt = (time.perf_counter() - t0) * 1e3
    if x is None:
        return ForceDistribution(np.full((n_feet, 3), np.nan), "failed", np.full(6, np.nan), dt, -1)

    forces = np.asarray(x).reshape(n_feet, 3)
    return ForceDistribution(
        forces=forces,
        status="ok",
        residual=A_eq @ np.asarray(x) - w,
        solve_ms=dt,
        iterations=-1,   # qpsolvers 不返回迭代数；需要时直接用 osqp 接口
    )
