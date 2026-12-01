"""M4：SRBD 线性凸 MPC（接触时序由 gait 给定，不做接触优化）。

结构参考：
    · Di Carlo et al. 2018, "Dynamic Locomotion in the MIT Cheetah 3 Through Convex MPC"
      —— 线性化 SRBD + QP、按步态给定接触序列、力正则。
    · OCS2 legged_robot —— 时域内的 ModeSchedule 与力约束组织。
    · SLE / legged_control —— 50 Hz MPC + 500 Hz WBC 的两层结构。
只搬结构，代码自写；状态/线性化复用 M2 的 `simplified.py`（A/B、Ad/Bd 已验证）。

离散化：
    x_{k+1} = Ad x_k + Bd u_k + c,   c = ∫exp(As)ds · B_g · g
    u_k = 四足接触力（世界系）。摆动腿的 u 由上下界固定为 0（不靠改 B 的结构，
    这样 OSQP 的稀疏结构在换步时不变，热启动可用）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .qp import friction_cone_rows
from .simplified import SRBDParams, srbd_discretize, srbd_linearize

Array = np.ndarray


@dataclass
class MpcConfig:
    dt: float = 0.010             # 预测步长（M2 结论：不要用 20 ms）
    horizon: int = 60             # 0.60 s ≥ 1.5 × (0.4 s 步态周期)
    mu: float = 0.6
    fz_min: float = 10.0
    fz_max: float = 120.0           # 单腿可实现的法向力上限（τ≤45 N·m / 力臂 0.4 m 量级）
    z_ref: float = 0.230          # 期望 CoM 高度（世界系）
    w_pos_xy: float = 1e-3
    w_z: float = 200.0
    w_theta: float = 50.0
    w_vxy: float = 20.0
    w_vz: float = 10.0
    w_omega: float = 5.0
    w_u: float = 0.03            # 力变量已按 mg/4 归一化：0.03 时 λ 量级≈mg/2（双足支撑）
    terminal_scale: float = 5.0
    eps: float = 1e-3
    max_iter: int = 8000

    @property
    def span(self) -> float:
        return self.dt * self.horizon


@dataclass
class MpcResult:
    forces: Array                 # (4,3) 第一步的接触力（世界系）
    status: str
    solve_ms: float
    pred: Array = field(default_factory=lambda: np.zeros((0, 12)))
    forces_seq: Array = field(default_factory=lambda: np.zeros((0, 4, 3)))


class SrbdMpc:
    def __init__(self, params: SRBDParams, cfg: MpcConfig | None = None):
        self.params = params
        self.cfg = cfg or MpcConfig()
        cfg = self.cfg

        A, B = srbd_linearize(params)
        self.Ad, self.Bd = srbd_discretize(A, B, cfg.dt)

        # 重力仿射项：x_{k+1} = Ad x + Bd u + c
        B_g = np.zeros((12, 3))
        B_g[6:9] = np.eye(3)
        _, Bd_g = srbd_discretize(A, B_g, cfg.dt)
        self.c = Bd_g @ np.asarray(params.gravity, dtype=float)

        self.nx, self.nu = 12, 12
        self.N = cfg.horizon
        self.nz = self.nx * (self.N + 1) + self.nu * self.N

        self.Q = np.diag([
            cfg.w_pos_xy, cfg.w_pos_xy, cfg.w_z,
            cfg.w_theta, cfg.w_theta, cfg.w_theta,
            cfg.w_vxy, cfg.w_vxy, cfg.w_vz,
            cfg.w_omega, cfg.w_omega, cfg.w_omega,
        ])
        self.Qf = cfg.terminal_scale * self.Q
        self.R = cfg.w_u * np.eye(self.nu)

        # 力变量归一化：ũ = u / (mg/4)，让 P 的条件数从 1e8 降到 1e5 量级
        self.F_scale = params.mass * 9.81 / 4.0
        self.cone = friction_cone_rows(cfg.mu, 4) * self.F_scale
        self.z_ref_offset = cfg.z_ref - params.com[2]
        self._solver = None
        self._setup_structure()

    # ------------------------------------------------------------------
    def _idx_x(self, k: int) -> slice:
        return slice(k * self.nx, (k + 1) * self.nx)

    def _idx_u(self, k: int) -> slice:
        base = self.nx * (self.N + 1)
        return slice(base + k * self.nu, base + (k + 1) * self.nu)

    def _build_A(self, Ad: Array, Bd: Array):
        import scipy.sparse as sp

        nx, nu, N = self.nx, self.nu, self.N
        nz = self.nz
        rows = nx * N + 4 * 4 * N + nx + nu * N
        A = np.zeros((rows, nz))
        r = 0
        for k in range(N):
            A[r:r + nx, self._idx_x(k)] = -Ad
            A[r:r + nx, self._idx_x(k + 1)] = np.eye(nx)
            A[r:r + nx, self._idx_u(k)] = -Bd * self.F_scale
            r += nx
        for k in range(N):
            b = self._idx_u(k).start
            for i in range(4):
                A[r:r + 4, b + 3 * i:b + 3 * i + 3] = self.cone
                r += 4
        for k in range(N):
            A[r:r + nu, self._idx_u(k)] = np.eye(nu)
            r += nu
        A[r:r + nx, self._idx_x(0)] = np.eye(nx)
        r += nx
        return sp.csc_matrix(A)

    def _setup_structure(self) -> None:
        """构建常数稀疏结构（P、A、l/u 的 pattern），换步时只更新数值。"""
        import scipy.sparse as sp

        cfg, nx, nu, N = self.cfg, self.nx, self.nu, self.N
        nz = self.nz

        # ---- P（对角块：状态 Q，控制 R）----
        P = np.zeros((nz, nz))
        for k in range(N + 1):
            Q = self.Qf if k == N else self.Q
            P[self._idx_x(k), self._idx_x(k)] = 2.0 * Q
        for k in range(N):
            P[self._idx_u(k), self._idx_u(k)] = 2.0 * self.R
        self.P_sparse = sp.csc_matrix(P)

        # ---- A：动力学 + 摩擦锥 + 上下界（由 _build_A 统一构建，便于换构型时重建）----
        self.A_sparse = self._build_A(self.Ad, self.Bd)
        self.rows = self.A_sparse.shape[0]
        rows_dyn = nx * N
        self._cone_start = rows_dyn
        self._bnd_start = rows_dyn + 4 * 4 * N

        # 常数下/上界（只有 cone 与动力学部分是常数）
        self.l_const = np.full(self.rows, -np.inf)
        self.u_const = np.full(self.rows, np.inf)
        for k in range(N):
            self.l_const[k * nx:(k + 1) * nx] = self.c
            self.u_const[k * nx:(k + 1) * nx] = self.c
        self.l_const[self._cone_start:self._bnd_start] = -np.inf
        self.u_const[self._cone_start:self._bnd_start] = 0.0

        self._q = np.zeros(nz)
        self._x_ref = np.zeros(nx)
        self._l = self.l_const.copy()
        self._u = self.u_const.copy()

    # ------------------------------------------------------------------
    def update_configuration(self, foot_arms: Array) -> None:
        """按当前足端力臂重建线性模型（Di Carlo 2018：每个 MPC 周期在当前构型线性化）。"""
        from scipy import sparse

        p, cfg = self.params, self.cfg
        I_inv = np.linalg.inv(p.inertia)
        B = np.zeros((12, 12))
        A = np.zeros((12, 12))
        A[0:3, 6:9] = np.eye(3)
        A[3:6, 9:12] = np.eye(3)
        dtau = np.zeros((3, 3))
        for i, r in enumerate(np.asarray(foot_arms, dtype=float)):
            B[6:9, 3 * i:3 * i + 3] = np.eye(3) / p.mass
            B[9:12, 3 * i:3 * i + 3] = I_inv @ np.array([[0, -r[2], r[1]],
                                                         [r[2], 0, -r[0]],
                                                         [-r[1], r[0], 0]])
            f0 = np.array([0.0, 0.0, p.mass * 9.81 / 4.0])
            dtau += np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]]) @ \
                    np.array([[0, -f0[2], 0], [f0[2], 0, 0], [0, 0, 0]])
        A[9:12, 3:6] = I_inv @ dtau
        self.Ad, self.Bd = srbd_discretize(A, B, cfg.dt)

        # 重建约束矩阵（结构应与初始化时一致，否则退回重新 setup）
        A_new = self._build_A(self.Ad, self.Bd)
        if A_new.nnz == self.A_sparse.nnz:
            self.A_sparse = A_new
            if self._solver is not None:
                self._solver.update(A=A_new)
        else:
            self.A_sparse = A_new
            self._solver = None
            self._setup_structure()

    def set_reference(self, v_cmd: float) -> None:
        self._x_ref = np.array([0.0, 0.0, self.z_ref_offset,
                                0.0, 0.0, 0.0,
                                v_cmd, 0.0, 0.0,
                                0.0, 0.0, 0.0])

    def _build_q(self) -> Array:
        """代价线性项：Σ (x-x_ref)ᵀ Q (x-x_ref) ⇒ q = -2 Q x_ref。"""
        q = self._q
        q[:] = 0.0
        for k in range(self.N + 1):
            Q = self.Qf if k == self.N else self.Q
            q[self._idx_x(k)] = -2.0 * (Q @ self._x_ref)
        return q

    def _build_bounds(self, x0: Array, contact: Array) -> None:
        """contact: (N,4) bool。支撑腿 fz∈[min,max]、切向自由；摆动腿 u=0。"""
        cfg = self.cfg
        l, u = self._l, self._u
        l[:] = self.l_const
        u[:] = self.u_const
        # x0 固定
        base = self._bnd_start + self.nu * self.N
        l[base:base + self.nx] = x0
        u[base:base + self.nx] = x0
        for k in range(self.N):
            row = self._bnd_start + k * self.nu
            for i in range(4):
                r = row + 3 * i
                if contact[k, i]:
                    l[r:r + 3] = [-np.inf, -np.inf, cfg.fz_min / self.F_scale]
                    u[r:r + 3] = [np.inf, np.inf, cfg.fz_max / self.F_scale]
                else:
                    l[r:r + 3] = 0.0
                    u[r:r + 3] = 0.0

    # ------------------------------------------------------------------
    def solve(self, x0: Array, contact: Array, v_cmd: float = 0.0) -> MpcResult:
        import osqp

        cfg = self.cfg
        self.set_reference(v_cmd)
        q = self._build_q()
        self._build_bounds(np.asarray(x0, dtype=float), np.asarray(contact, dtype=bool))

        t0 = time.perf_counter()
        if self._solver is None:
            self._solver = osqp.OSQP()
            self._solver.setup(self.P_sparse, q, self.A_sparse, self._l, self._u,
                               warm_starting=True, verbose=False,
                               eps_abs=cfg.eps, eps_rel=cfg.eps,
                               max_iter=cfg.max_iter, polishing=False)
        else:
            self._solver.update(q=q, l=self._l, u=self._u)
        res = self._solver.solve()
        solve_ms = (time.perf_counter() - t0) * 1e3

        if res.info.status_val not in (1, 2):
            return MpcResult(np.zeros((4, 3)), "infeasible", solve_ms)

        z = np.array(res.x)
        u0 = z[self._idx_u(0)].reshape(4, 3) * self.F_scale
        pred = np.vstack([z[self._idx_x(k)] for k in range(self.N + 1)])
        seq = np.array([z[self._idx_u(k)].reshape(4, 3) * self.F_scale for k in range(self.N)])
        return MpcResult(u0, "ok", solve_ms, pred, seq)
