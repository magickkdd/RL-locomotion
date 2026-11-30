"""M3：浮动基座 WBC（TSID 结构）。

结构来源（只搬组织方式，接口按 Go2 重写）：
    · Del Prete et al. 2015, "Whole-Body Non-Rigid Contact Dynamics" / TSID：
      决策变量 (q̈, τ, λ)，动力学等式 + 硬接触约束，任务进代价。
    · Kim et al. 2019 (MIT Cheetah WBIC)：软任务加权 + 接触力可行域。
    · legged_control (ETH RSL) WeightedWbc：同样的 QP 组织。
    · OCS2 legged_robot：λ 的力矩参考点与足端雅可比的约定。
    （均为开源实现，仅借鉴结构；本文件代码为本项目自写。）

关键约定（M0–M2 的坑，必须在这里对齐）：
    1. λ 作用在足端**frame 原点**（世界系），力矩参考点由 Jᵀλ 自动落在 CoM 处；
       足端球心与 frame 的 2.2 cm 偏差作为已知近似记录在文档里。
    2. 重力前馈用 MuJoCo 的 15.206 kg（149.2 N），不是 Pinocchio 的 16.087 kg（157.9 N）：
       h ← h + J_comᵀ (m_mjcf − m_pin) g。
    3. MuJoCo 的 armature=0.01 加到 M 对角；joint damping=2 作为广义力并入 h。
    4. τ 的上下限取 MJCF 的 ctrlrange。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pinocchio as pin

from .model import SIDES, Go2Model
from .qp import friction_cone_rows
from .spatial import skew

Array = np.ndarray


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass
class WbcConfig:
    mu: float = 0.6               # 摩擦系数（MJCF 足端 0.8，这里保守取 0.6）
    lam_min: float = 1.0          # 单足最小法向力 [N]
    w_com: float = 10.0
    w_ori: float = 10.0
    w_post: float = 0.1
    reg_lam: float = 1e-5
    reg_tau: float = 1e-7
    kp_com: float = 100.0
    kd_com: float = 20.0
    kp_ori: float = 100.0
    kd_ori: float = 20.0
    kp_post: float = 100.0
    kd_post: float = 20.0
    eps: float = 1e-5             # OSQP 精度：1e-5 时残差 ~1e-4，够 WBC 用
    max_iter: int = 4000
    polish: bool = False


@dataclass
class WbcOutput:
    tau: Array                    # (12,) 关节力矩，Pinocchio 关节顺序
    lam: Array                    # (4,3) 接触力，世界系
    qdd: Array                    # (18,)
    status: str                   # "ok" / "infeasible"
    solve_ms: float
    residuals: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 从 MJCF 读模型一致性参数
# ---------------------------------------------------------------------------
@dataclass
class PlantParams:
    mass: float                   # MJCF 整机质量
    armature: Array               # (12,) 关节 armature
    damping: Array                # (12,) 关节阻尼
    tau_min: Array
    tau_max: Array


def plant_params_from_mjcf(xml: str | Path, robot: Go2Model) -> PlantParams:
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(xml))
    leg = robot.leg_joint_names            # Pinocchio 关节顺序
    jid = {leg[k]: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, leg[k]) for k in range(12)}
    dof = np.array([m.jnt_dofadr[jid[n]] for n in leg])

    # 执行器 ctrlrange（按关节名映射）
    tau_lo = np.zeros(12)
    tau_hi = np.zeros(12)
    trn = np.asarray(m.actuator_trnid)[:, 0]
    for k, name in enumerate(leg):
        a = int(np.where(trn == jid[name])[0][0])
        tau_lo[k], tau_hi[k] = m.actuator_ctrlrange[a]

    return PlantParams(
        mass=float(m.body_mass[1:].sum()),
        armature=np.array(m.dof_armature[dof]),
        damping=np.array(m.dof_damping[dof]),
        tau_min=tau_lo,
        tau_max=tau_hi,
    )


# ---------------------------------------------------------------------------
# WBC
# ---------------------------------------------------------------------------
class Wbc:
    def __init__(self, robot: Go2Model, plant: PlantParams, cfg: WbcConfig | None = None):
        self.robot = robot
        self.plant = plant
        self.cfg = cfg or WbcConfig()
        self.model = robot.model
        self.data = robot.data
        self.nv = robot.nv
        self.nj = 12

        self.idx_v = robot.leg_v_indices                 # (12,) 关节在 v 中的位置
        self.S = np.zeros((self.nv, self.nj))            # S(18x12)：S @ τ 给出广义力
        self.S[self.idx_v, np.arange(self.nj)] = 1.0

        self.base_fid = self.model.getFrameId("base")
        self.foot_fid = [self.model.getFrameId(f"{s}_foot") for s in SIDES]

        self.mass_pin = robot.mass
        # h 的重力项在 Pinocchio 里是 +m*g*(0,0,1)；这里按 MJCF 质量修正
        self.delta_g = np.array([0.0, 0.0, 9.81]) * (plant.mass - self.mass_pin)
        self.lam_min_vec = self.cfg.lam_min * np.ones(4)

        self.cone = friction_cone_rows(self.cfg.mu, 4)    # (4,3)，A f <= 0
        self._last_tau = np.zeros(12)
        self._solver = None                                # 常驻 OSQP（热启动）
        self._qp_shape = None

    # ---- 动力学量 --------------------------------------------------------
    def mass_matrix(self, q: Array) -> Array:
        M = np.array(pin.crba(self.model, self.data, q), dtype=float)
        # armature 只加在关节自由度上（MuJoCo 的 0.01，Pinocchio 模型里没有）
        M[self.idx_v, self.idx_v] += self.plant.armature
        return M

    def bias_force(self, q: Array, v: Array) -> Array:
        """h = C v + g。重力项换成 MJCF 质量；关节阻尼作为广义力并入。"""
        h = np.array(pin.nle(self.model, self.data, q, v), dtype=float)
        Jcom = self.com_jacobian(q)
        h += Jcom.T @ self.delta_g
        h[self.idx_v] += self.plant.damping * v[self.idx_v]
        return h

    def com_jacobian(self, q: Array) -> Array:
        return np.array(pin.jacobianCenterOfMass(self.model, self.data, q), dtype=float)

    def contact_jacobians(self, q: Array) -> Array:
        """四足 3x18 线速度雅可比（足端 frame 原点，世界对齐）。"""
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        Js = []
        for fid in self.foot_fid:
            J6 = pin.getFrameJacobian(self.model, self.data, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
            Js.append(np.array(J6, dtype=float)[:3])
        return np.vstack(Js)                              # (12,18)

    def contact_jdot_v(self, q: Array, v: Array, h: float = 1e-5) -> Array:
        """J̇_c v 的有限差分：J̇ v ≈ (J(q+h v) - J(q)) v / h。"""
        J0 = self.contact_jacobians(q)
        q2 = pin.integrate(self.model, q, h * v)
        J1 = self.contact_jacobians(q2)
        return ((J1 - J0) / h) @ v

    # ---- 求解 ------------------------------------------------------------
    def compute(self, q: Array, v: Array,
                p_des: Array, R_des: Array, q_des: Array) -> WbcOutput:
        from qpsolvers import solve_qp
        from scipy import sparse

        cfg = self.cfg
        nc = 12

        M = self.mass_matrix(q)
        h = self.bias_force(q, v)
        Jc = self.contact_jacobians(q)
        Jc_dot_v = self.contact_jdot_v(q, v)

        Jcom = self.com_jacobian(q)
        com = np.array(pin.centerOfMass(self.model, self.data, q, v))
        vcom = np.array(self.data.vcom[0])

        pin.updateFramePlacements(self.model, self.data)
        Rb = np.array(self.data.oMf[self.base_fid].rotation)
        w_body = v[3:6]                                    # 本体系角速度
        w_world = Rb @ w_body
        Rerr = R_des @ Rb.T
        ori_err = np.array(pin.log3(Rerr))

        # 任务加速度（忽略 J̇ 的次要项：站立/小速度下可忽略，已记录）
        a_com = cfg.kp_com * (p_des - com) + cfg.kd_com * (0.0 - vcom)
        a_ori = cfg.kp_ori * ori_err + cfg.kd_ori * (0.0 - w_world)
        q_j = q[self.idx_q]
        v_j = v[self.idx_v]
        a_post = cfg.kp_post * (q_des - q_j) + cfg.kd_post * (0.0 - v_j)

        # 姿态任务：base frame 的世界对齐角雅可比（行 3:6），与 qdd 的角加速度对应
        Jb6 = pin.getFrameJacobian(self.model, self.data, self.base_fid,
                                   pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        Jori = np.array(Jb6, dtype=float)[3:6]
        Jpost = np.zeros((self.nj, self.nv))
        Jpost[np.arange(self.nj), self.idx_v] = 1.0

        # 代价：w ||J q̈ - a||²
        n = self.nv + 2 * nc              # [q̈(18), τ(12), λ(12)] = 42
        H = np.zeros((n, n))
        g = np.zeros(n)
        for w, J, a in ((cfg.w_com, Jcom, a_com), (cfg.w_ori, Jori, a_ori), (cfg.w_post, Jpost, a_post)):
            H[:self.nv, :self.nv] += 2.0 * w * (J.T @ J)
            g[:self.nv] += -2.0 * w * (J.T @ a)
        H[:self.nv, :self.nv] += 2e-8 * np.eye(self.nv)
        H[self.nv:self.nv + nc, self.nv:self.nv + nc] += 2.0 * cfg.reg_lam * np.eye(nc)
        H[self.nv + nc:, self.nv + nc:] += 2.0 * cfg.reg_tau * np.eye(nc)

        # 等式：动力学 + 硬接触（不滑）
        A_eq = np.zeros((self.nv + nc, n))
        A_eq[:self.nv, :self.nv] = M
        A_eq[:self.nv, self.nv:self.nv + nc] = -self.S      # S(18x12) @ τ
        A_eq[:self.nv, self.nv + nc:] = -Jc.T
        b_eq = np.r_[-h, -Jc_dot_v]
        A_eq[self.nv:, :self.nv] = Jc

        # 不等式：摩擦锥 + 法向力下限
        G = np.zeros((4 * 5, n))
        hh = np.zeros(4 * 5)
        for k in range(4):
            G[k * 5:k * 5 + 4, self.nv + 3 * k:self.nv + 3 * k + 3] = self.cone
            G[k * 5 + 4, self.nv + 3 * k + 2] = -1.0
            hh[k * 5 + 4] = -cfg.lam_min

        lb = np.full(n, -np.inf)
        ub = np.full(n, np.inf)
        lb[self.nv + nc:] = self.plant.tau_min
        ub[self.nv + nc:] = self.plant.tau_max

        # 变量上下界合并进线性不等式（OSQP 直接支持 box，但合并后只更新一组 A/l/u）
        x = self._solve_qp(H, g, G, hh, A_eq, b_eq, lb, ub)
        dt_ms = self._last_solve_ms

        if x is None:
            return WbcOutput(tau=self._last_tau, lam=np.zeros((4, 3)), qdd=np.zeros(self.nv),
                             status="infeasible", solve_ms=dt_ms, residuals={})

        qdd = x[:self.nv]
        tau = x[self.nv:self.nv + nc]
        lam = x[self.nv + nc:].reshape(4, 3)
        self._last_tau = tau.copy()

        # 残差自检（供测试与日志）
        dyn = M @ qdd + h - self.S @ tau - Jc.T @ lam.reshape(-1)
        slip = Jc @ qdd + Jc_dot_v
        cone = np.max(np.concatenate([[np.max(self.cone @ lam[k])] for k in range(4)]))
        return WbcOutput(
            tau=tau, lam=lam, qdd=qdd, status="ok", solve_ms=dt_ms,
            residuals={
                "dyn": float(np.linalg.norm(dyn)),
                "slip": float(np.linalg.norm(slip)),
                "cone": float(cone),
                "lam_min": float(lam[:, 2].min()),
            },
        )

    # ---- OSQP 常驻求解 ---------------------------------------------------
    def _solve_qp(self, P, q, G, h, A, b, lb, ub):
        import osqp
        from scipy import sparse

        cfg = self.cfg
        # 统一成 [等式; 不等式; 下界; 上界]，全部稠密 -> CSC（稀疏结构固定，可热启动 update）
        rows = G.shape[0] + A.shape[0] + 2 * P.shape[0]
        Au = np.zeros((rows, P.shape[0]))
        lo = np.zeros(rows)
        hi = np.zeros(rows)
        r = 0
        Au[r:r + A.shape[0]] = A
        lo[r:r + A.shape[0]] = b
        hi[r:r + A.shape[0]] = b
        r += A.shape[0]
        Au[r:r + G.shape[0]] = G
        lo[r:r + G.shape[0]] = -np.inf
        hi[r:r + G.shape[0]] = h
        r += G.shape[0]
        Au[r:r + P.shape[0]] = np.eye(P.shape[0])
        lo[r:r + P.shape[0]] = lb
        hi[r:r + P.shape[0]] = ub

        t0 = time.perf_counter()
        if self._solver is None:
            self._solver = osqp.OSQP()
            self._solver.setup(sparse.csc_matrix(P), q, sparse.csc_matrix(Au), lo, hi,
                               warm_starting=True, verbose=False,
                               eps_abs=cfg.eps, eps_rel=cfg.eps,
                               max_iter=cfg.max_iter, polishing=cfg.polish)
        else:
            self._solver.update(P=sparse.csc_matrix(P), q=q,
                                A=sparse.csc_matrix(Au), l=lo, u=hi)
        res = self._solver.solve()
        self._last_solve_ms = (time.perf_counter() - t0) * 1e3
        if res.info.status_val not in (1, 2):        # solved / solved inaccurate
            return None
        return np.array(res.x)

    @property
    def idx_q(self) -> Array:
        return self.robot.leg_q_indices

    def stance_errors(self, q: Array, p_des: Array, R_des: Array) -> tuple[float, float, float]:
        """返回 (CoM 水平误差, roll, pitch)（deg）。"""
        com = np.array(pin.centerOfMass(self.model, self.data, q))
        ep = float(np.linalg.norm((com - p_des)[:2]))
        pin.updateFramePlacements(self.model, self.data)
        Rb = np.array(self.data.oMf[self.base_fid].rotation)
        Rrel = Rb @ R_des.T
        rpy = pin.rpy.matrixToRpy(Rrel)
        return ep, float(np.degrees(rpy[0])), float(np.degrees(rpy[1]))
