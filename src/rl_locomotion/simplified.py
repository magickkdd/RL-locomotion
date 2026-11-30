"""M2 简化模型：SRBD（单刚体动力学）+ LIPM/DCM。

SRBD 状态（12 维）：
    x = [p(3), θ(3), v(3), ω(3)]
    p  : 整机 CoM 位置（世界系）
    θ  : 机体相对「标称姿态」的旋转矢量（世界系），标称 = home 构型
    v  : CoM 速度（世界系）
    ω  : 机体角速度（本体系，与 MuJoCo free joint 的 qvel[3:6] 一致）

输入：
    u = (4,3) 四足接触力（世界系），标称 u0 = QP 解出的静平衡力
    ext_force / ext_moment：外部扰动力旋量（作用于 CoM，世界系）

坐标约定（推导前先定死，避免事后改口径）：
    B 系 = home 姿态下的「世界对齐系」，即 R_world_B(home) = I。
    因此 θ=0、ω=0、f_world 可以直接当作 B 系量使用；
    位置仍用绝对世界系，重力恒为 (0,0,-9.81)。

线性化点（固定，不随实验变）：home q、v=0、u=u0
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import Go2Model, SIDES
from .qp import distribute_forces
from .spatial import skew

Array = np.ndarray
GRAVITY = np.array([0.0, 0.0, -9.81])
FOOT_RADIUS = 0.022       # MJCF 足端球半径；URDF 无接触几何，按此对齐


# ---------------------------------------------------------------------------
# SO(3) 小工具（不引入 Pinocchio，保持本模块独立可测）
# ---------------------------------------------------------------------------
def exp3(theta: Array) -> Array:
    th = float(np.linalg.norm(theta))
    K = skew(theta)
    if th < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + np.sin(th) / th * K + (1.0 - np.cos(th)) / (th * th) * (K @ K)


def log3(R: Array) -> Array:
    """旋转矩阵 -> 旋转矢量；对接近 0 和接近 π 的情形都做处理。"""
    cos_th = (np.trace(R) - 1.0) / 2.0
    cos_th = float(np.clip(cos_th, -1.0, 1.0))
    th = np.arccos(cos_th)
    if th < 1e-9:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if abs(np.pi - th) < 1e-6:
        # 用对称部分开方，避免 1/sin(th) 发散
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0.0, None))
        k = int(np.argmax(axis))
        if axis[k] > 0:
            axis = A[:, k] / axis[k]
        axis = axis / max(np.linalg.norm(axis), 1e-12)
        return th * axis
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * np.sin(th))
    return th * w


def jr_inv(theta: Array) -> Array:
    """右雅可比逆：θ̇ = J_r(θ)^{-1} ω_body（θ 为世界系旋转矢量）。"""
    th = float(np.linalg.norm(theta))
    K = skew(theta)
    if th < 1e-6:
        return np.eye(3) + 0.5 * K + (1.0 / 12.0) * (K @ K)
    coef = 1.0 / (th * th) - (1.0 + np.cos(th)) / (2.0 * th * np.sin(th))
    return np.eye(3) + (1.0 - np.cos(th)) / (th * th) * K + coef * (K @ K)


def angle_between(Ra: Array, Rb: Array) -> float:
    """两个姿态之间的夹角 [rad]。"""
    return float(np.linalg.norm(log3(Ra.T @ Rb)))


# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------
@dataclass
class SRBDParams:
    mass: float                    # 整机质量 [kg]
    inertia: Array                 # 3x3，CoM 处、B 系 [kg m^2]
    foot_arms: Array               # (4,3)，CoM -> 足端的力臂，B 系
    nominal_forces: Array          # (4,3)，静平衡接触力，世界系
    com: Array                     # 标称 CoM 位置，世界系
    base_com_offset: Array         # 3，基座质心 - 整机 CoM，B 系（外力作用点换算用）
    gravity: Array = None

    def __post_init__(self):
        if self.gravity is None:
            self.gravity = GRAVITY.copy()

    @property
    def n_feet(self) -> int:
        return self.foot_arms.shape[0]


def _composite_inertia(entries) -> tuple[float, Array]:
    """entries: [(m, I_world_about_body_com, com_world)] -> (总质量, 绕整机 CoM 的惯性)。"""
    mass = sum(e[0] for e in entries)
    com = sum(e[0] * e[2] for e in entries) / mass
    I = np.zeros((3, 3))
    for m, Iw, c in entries:
        r = c - com
        I += Iw + m * (float(r @ r) * np.eye(3) - np.outer(r, r))
    return float(mass), I


def srbd_params_from_pinocchio(robot: Go2Model, q_home: Array | None = None) -> SRBDParams:
    """从 Pinocchio（URDF，16.087 kg）构造 SRBD 参数。

    注意：这个质量比 MuJoCo 的 15.206 kg 多 0.881 kg（转子按质量建模，
    见 docs/assets.md）。用它做预测会带来系统性偏差，作为对照变体使用。
    """
    import pinocchio as pin

    q = robot.home_q() if q_home is None else q_home
    pin.forwardKinematics(robot.model, robot.data, q)
    pin.updateFramePlacements(robot.model, robot.data)

    entries = []
    for i in range(1, robot.model.njoints):
        inertia = robot.model.inertias[i]
        if inertia.mass <= 0.0:
            continue
        M = robot.data.oMi[i]
        R = np.array(M.rotation)
        c = np.array(M.translation + R @ inertia.lever)
        entries.append((float(inertia.mass), R @ np.array(inertia.inertia) @ R.T, c))
    mass, I_world = _composite_inertia(entries)

    com = np.array(pin.centerOfMass(robot.model, robot.data, q))
    feet = robot.foot_positions(q) - np.array([0.0, 0.0, FOOT_RADIUS])

    # 基座 body 的质心（URDF base 链接）
    base_id = robot.model.getJointId("root_joint")
    Mb = robot.data.oMi[base_id]
    base_com = np.array(Mb.translation + np.array(Mb.rotation) @ robot.model.inertias[base_id].lever)

    return _build_params(mass, I_world, com, feet, base_com)


def srbd_params_from_mjcf(xml: str | Path, qpos: Array | None = None) -> SRBDParams:
    """从 MuJoCo MJCF（15.206 kg，与仿真一致）构造 SRBD 参数。

    qpos=None 时用 home 关键帧（项目的固定线性化点）；传入其它构型则在该
    构型处重新线性化 —— 用于验证「线性化点失配」的影响。
    质量/惯性取各 body 的合成值（SRBD 的「忽略腿运动」假设）。
    """
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key >= 0:
        mujoco.mj_resetDataKeyframe(m, d, key)
    if qpos is not None:
        d.qpos[:] = np.asarray(qpos, dtype=float)
    mujoco.mj_forward(m, d)

    entries = []
    for b in range(1, m.nbody):
        if m.body_mass[b] <= 0.0:
            continue
        R = d.xmat[b].reshape(3, 3)
        Iw = R @ np.diag(np.array(m.body_inertia[b])) @ R.T
        entries.append((float(m.body_mass[b]), Iw, np.array(d.xipos[b])))
    mass, I_world = _composite_inertia(entries)

    com = sum(m.body_mass[b] * np.array(d.xipos[b]) for b in range(1, m.nbody)) / mass
    feet = []
    for side in SIDES:
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, side)
        p_geom = np.array(d.geom_xpos[gid])
        radius = float(m.geom_size[gid][0])      # 足端为球体，接触点在球底
        feet.append(p_geom - np.array([0.0, 0.0, radius]))
    feet = np.array(feet)

    base_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    base_com = np.array(d.xipos[base_id])

    return _build_params(mass, I_world, com, feet, base_com)


def _build_params(mass, I_world, com, feet, base_com) -> SRBDParams:
    """所有量都在「home 姿态下与世界对齐」的 B 系里表达。

    因为 B 系在 home 时与世界系重合，世界惯量 I_world(home)、世界足端位置与
    CoM 之差可以直接当作 B 系量；θ 就是从 home 算起的世界系旋转矢量。
    """
    arms = feet - com
    base_off = base_com - com

    weight = np.array([0.0, 0.0, mass * 9.81])
    fd = distribute_forces(arms, weight, total_moment=np.zeros(3), mu=0.6, fz_min=0.5)
    if fd.status != "ok":
        raise RuntimeError("静平衡力分配失败")
    # 回填使合力/合力矩严格等于目标（消掉 OSQP 的 1e-5 级残差，保持线性化点精确）
    f0 = _exact_equilibrium(arms, weight, fd.forces)

    return SRBDParams(
        mass=mass, inertia=I_world, foot_arms=arms, nominal_forces=f0,
        com=com, base_com_offset=base_off,
    )


def _exact_equilibrium(arms: Array, weight: Array, f_init: Array) -> Array:
    """在满足摩擦锥的解附近，用最小二乘补一个零空间修正，使 Σf=mg、Σr×f=0 精确成立。"""
    n = arms.shape[0]
    A = np.zeros((6, 3 * n))
    for i in range(n):
        A[:3, 3 * i:3 * i + 3] = np.eye(3)
        A[3:, 3 * i:3 * i + 3] = skew(arms[i])
    b = np.r_[weight, np.zeros(3)]
    x0 = f_init.reshape(-1)
    # 最小化 ||x-x0|| 且 A x = b：x = x0 + A⁺(b - A x0)
    corr = np.linalg.pinv(A) @ (b - A @ x0)
    return (x0 + corr).reshape(n, 3)


# ---------------------------------------------------------------------------
# 非线性 SRBD
# ---------------------------------------------------------------------------
def srbd_dynamics(p: SRBDParams, x: Array, u: Array,
                  ext_force: Array | None = None,
                  ext_moment: Array | None = None) -> Array:
    """x_dot = f(x, u)。u 为 (n_feet,3) 世界系接触力（总量，不是扰动量）。"""
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    theta = x[3:6]
    v = x[6:9]
    w = x[9:12]
    R = exp3(theta)

    f_sum = u.sum(axis=0)
    if ext_force is not None:
        f_sum = f_sum + np.asarray(ext_force, dtype=float)

    # 本体系力矩：τ = Σ r_i × (Rᵀ f_i)
    ft_b = u @ R            # (n_feet,3) == (Rᵀ f_i)ᵀ
    tau_b = np.sum(np.cross(p.foot_arms, ft_b), axis=0)
    if ext_moment is not None:
        tau_b = tau_b + R.T @ np.asarray(ext_moment, dtype=float)

    I = p.inertia
    w_dot = np.linalg.solve(I, tau_b - np.cross(w, I @ w))
    return np.r_[
        v,
        jr_inv(theta) @ w,
        f_sum / p.mass + p.gravity,
        w_dot,
    ]


def srbd_integrate(p: SRBDParams, x0: Array, u_seq: Array, dt: float,
                   ext_seq: tuple[Array, Array] | None = None, substeps: int = 4) -> Array:
    """RK4 积分；u_seq: (T, n_feet, 3)，每个采样点保持零阶。返回 (T+1,12)。"""
    xs = np.zeros((len(u_seq) + 1, 12))
    xs[0] = x0
    h = dt / substeps
    for k in range(len(u_seq)):
        x = xs[k]
        u = u_seq[k]
        ef, em = (None, None) if ext_seq is None else (ext_seq[0][k], ext_seq[1][k])
        for _ in range(substeps):
            k1 = srbd_dynamics(p, x, u, ef, em)
            k2 = srbd_dynamics(p, x + 0.5 * h * k1, u, ef, em)
            k3 = srbd_dynamics(p, x + 0.5 * h * k2, u, ef, em)
            k4 = srbd_dynamics(p, x + h * k3, u, ef, em)
            x = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        xs[k + 1] = x
    return xs


# ---------------------------------------------------------------------------
# 线性化与离散化
# ---------------------------------------------------------------------------
def srbd_linearize(p: SRBDParams) -> tuple[Array, Array]:
    """在 (x=0, u=u0) 处的连续 A(12x12)、B(12x12)。"""
    A = np.zeros((12, 12))
    A[0:3, 6:9] = np.eye(3)          # ṗ = v
    A[3:6, 9:12] = np.eye(3)         # θ̇ = ω（线性点 Jr⁻¹ = I）

    # ∂ω̇/∂θ = I⁻¹ Σ skew(r_i) skew(f0_i)
    dtau_dtheta = np.zeros((3, 3))
    for r, f in zip(p.foot_arms, p.nominal_forces):
        dtau_dtheta += skew(r) @ skew(f)
    A[9:12, 3:6] = np.linalg.solve(p.inertia, dtau_dtheta)

    B = np.zeros((12, 3 * p.n_feet))
    for i, r in enumerate(p.foot_arms):
        B[6:9, 3 * i:3 * i + 3] = np.eye(3) / p.mass
        B[9:12, 3 * i:3 * i + 3] = np.linalg.solve(p.inertia, skew(r))
    return A, B


def srbd_discretize(A: Array, B: Array, dt: float) -> tuple[Array, Array]:
    """精确零阶保持离散化：Ad = expm(A dt)，Bd = ∫₀^dt expm(A s) ds · B。"""
    from scipy.linalg import expm

    n, m = B.shape
    aug = np.zeros((n + m, n + m))
    aug[:n, :n] = A
    aug[:n, n:] = B
    e = expm(aug * dt)
    return e[:n, :n], e[:n, n:]


def srbd_linearize_fd(p: SRBDParams, eps: float = 1e-6) -> tuple[Array, Array]:
    """中心差分求 A/B（围绕 x=0、u=u0），用于验收解析式。"""
    import numpy as np

    x0 = np.zeros(12)
    u0 = p.nominal_forces.reshape(-1)

    def f(x, u_flat):
        return srbd_dynamics(p, x, u_flat.reshape(p.n_feet, 3))

    A = np.zeros((12, 12))
    B = np.zeros((12, 3 * p.n_feet))
    for j in range(12):
        e = np.zeros(12)
        e[j] = eps
        A[:, j] = (f(x0 + e, u0) - f(x0 - e, u0)) / (2 * eps)
    for j in range(3 * p.n_feet):
        e = np.zeros(3 * p.n_feet)
        e[j] = eps
        B[:, j] = (f(x0, u0 + e) - f(x0, u0 - e)) / (2 * eps)
    return A, B


def srbd_step_linear(p: SRBDParams, Ad: Array, Bd: Array, x: Array, u_pert: Array) -> Array:
    """离散线性模型一步：x⁺ = Ad x + Bd (u - u0)。"""
    return Ad @ x + Bd @ np.asarray(u_pert, dtype=float).reshape(-1)


# ---------------------------------------------------------------------------
# LIPM / DCM（对照用）
# ---------------------------------------------------------------------------
def lipm_omega(z_com: float, g: float = 9.81) -> float:
    """LIPM 的自然频率 ω = sqrt(g / z_c)。"""
    if z_com <= 0:
        raise ValueError("z_com 必须为正")
    return float(np.sqrt(g / z_com))


def lipm_dynamics(x: float, xdot: float, p_zmp: float, omega: float) -> tuple[float, float]:
    """ẍ = ω² (x - p)。返回 (ẋ, ẍ)。"""
    return xdot, omega * omega * (x - p_zmp)


def lipm_state_space(omega: float) -> tuple[Array, Array]:
    """[x, ẋ] 的 A (2x2)、B (2x1)（输入为 ZMP p）。"""
    return np.array([[0.0, 1.0], [omega * omega, 0.0]]), np.array([[0.0], [-omega * omega]])


def lipm_step_closed_form(x0: float, v0: float, p_zmp: float, omega: float, t: float) -> tuple[float, float]:
    """常 ZMP 下的解析解，用于验证积分器与离散化。"""
    ch, sh = np.cosh(omega * t), np.sinh(omega * t)
    x = p_zmp + (x0 - p_zmp) * ch + (v0 / omega) * sh
    v = omega * (x0 - p_zmp) * sh + v0 * ch
    return float(x), float(v)


def dcm(x: float, xdot: float, omega: float) -> float:
    """发散质心分量 ξ = x + ẋ/ω。"""
    return float(x + xdot / omega)


def capture_point(x: float, xdot: float, omega: float) -> float:
    """捕获点 = DCM（使机器人恰好停住的落脚点，常 ZMP 假设下）。"""
    return dcm(x, xdot, omega)


def dcm_dynamics(xi: float, p_zmp: float, omega: float) -> float:
    """ξ̇ = ω (ξ - p)，不稳定模态。"""
    return float(omega * (xi - p_zmp))
