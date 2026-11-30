"""手写 RNEA（不调用 pinocchio::rnea / aba）。

目的：把 Featherstone 的递推从公式变成代码，并用 Pinocchio 的解析结果
      作为 oracle 做数值验收。

数据来源：只用 Pinocchio 的 URDF 解析结果（关节树、placement、轴、惯量），
          不调用它的任何动力学算法。测试因此验证的是「算法实现」而不是
          「URDF 解析」——解析的可信度由 M0 的 FK 交叉检查兜底。

约定（与 Pinocchio 一致，务必与 Featherstone 教材区分）：
    空间运动向量 v = [v_lin(3); w_ang(3)]   # linear-first
    空间力向量   f = [f(3);     n(3)]
    关节子空间 S 的列是该关节单位速度对应的 6D 运动
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .spatial import force_cross, force_transform, motion_cross, motion_transform, spatial_inertia

GRAVITY = np.array([0.0, 0.0, -9.81])


# ---------------------------------------------------------------------------
# 树结构
# ---------------------------------------------------------------------------
@dataclass
class JointSpec:
    name: str
    parent: int          # 父关节在数组中的下标（-1 表示 universe）
    kind: str            # freeflyer / RX / RY / RZ / PX / ...
    axis: np.ndarray     # 单位轴（revolute/prismatic）；freeflyer 为 None
    R_p: np.ndarray      # 父关节系 -> 本关节系的旋转（不动部分）
    t_p: np.ndarray      # 父关节系 -> 本关节系的平移
    idx_q: int
    nq: int
    idx_v: int
    nv: int
    inertia6: np.ndarray


@dataclass
class Tree:
    joints: list[JointSpec]
    nq: int
    nv: int

    @property
    def n(self) -> int:
        return len(self.joints)


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues：绕单位轴转 angle。"""
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def _quat_to_R(q: np.ndarray) -> np.ndarray:
    """(x, y, z, w) 四元数 -> 旋转矩阵（Pinocchio freeflyer 的顺序）。"""
    x, y, z, w = q
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n == 0.0:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


_KIND = {
    "JointModelRX": ("R", np.array([1.0, 0.0, 0.0])),
    "JointModelRY": ("R", np.array([0.0, 1.0, 0.0])),
    "JointModelRZ": ("R", np.array([0.0, 0.0, 1.0])),
    "JointModelPX": ("P", np.array([1.0, 0.0, 0.0])),
    "JointModelPY": ("P", np.array([0.0, 1.0, 0.0])),
    "JointModelPZ": ("P", np.array([0.0, 0.0, 1.0])),
    "JointModelFreeFlyer": ("F", None),
}


def tree_from_pinocchio(model) -> Tree:
    """从 Pinocchio 模型抽取最小树描述（不含任何动力学算法）。"""
    joints: list[JointSpec] = []
    for i in range(model.njoints):
        jm = model.joints[i]
        if i == 0:
            # universe：Pinocchio 里是个占位关节（idx_q = -1），这里显式归一为 fixed
            joints.append(JointSpec(
                name=str(model.names[i]), parent=-1, kind="fixed", axis=None,
                R_p=np.eye(3), t_p=np.zeros(3),
                idx_q=0, nq=0, idx_v=0, nv=0, inertia6=np.zeros((6, 6)),
            ))
            continue
        short = jm.shortname()
        if short not in _KIND:
            raise NotImplementedError(f"暂不支持的关节类型: {short} ({model.names[i]})")
        kind, axis = _KIND[short]
        M = model.jointPlacements[i]
        inertia = model.inertias[i]
        In = spatial_inertia(inertia.mass, inertia.lever, inertia.inertia)
        joints.append(JointSpec(
            name=str(model.names[i]),
            parent=int(model.parents[i]),
            kind=kind,
            axis=axis,
            R_p=np.array(M.rotation, dtype=float).copy(),
            t_p=np.array(M.translation, dtype=float).copy(),
            idx_q=int(jm.idx_q),
            nq=int(jm.nq),
            idx_v=int(jm.idx_v),
            nv=int(jm.nv),
            inertia6=In,
        ))
    return Tree(joints=joints, nq=int(model.nq), nv=int(model.nv))


# ---------------------------------------------------------------------------
# 前向运动学
# ---------------------------------------------------------------------------
def _local_transform(j: JointSpec, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (R, t, S)，S 为 6 x nv 的关节子空间。"""
    qi = q[j.idx_q: j.idx_q + j.nq]
    if j.kind == "fixed":
        return np.eye(3), np.zeros(3), np.zeros((6, 0))
    if j.kind == "F":
        R = _quat_to_R(qi[3:7])
        t = np.array(qi[0:3], dtype=float)
        S = np.eye(6)
        return R, t, S
    if j.kind == "R":
        R = _axis_rotation(j.axis, float(qi[0]))
        t = np.zeros(3)
        S = np.r_[np.zeros(3), j.axis].reshape(6, 1)
        return R, t, S
    if j.kind == "P":
        R = np.eye(3)
        t = j.axis * float(qi[0])
        S = np.r_[j.axis, np.zeros(3)].reshape(6, 1)
        return R, t, S
    raise NotImplementedError(j.kind)


def forward_kinematics(tree: Tree, q: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """每个关节系的 (R, t)，世界系（universe）为基准。"""
    out: list[tuple[np.ndarray, np.ndarray]] = [(np.eye(3), np.zeros(3))] * tree.n
    for i, j in enumerate(tree.joints):
        if j.parent < 0:
            out[i] = (np.eye(3), np.zeros(3))
            continue
        Rp, tp = out[j.parent]
        Rl, tl, _ = _local_transform(j, q)
        # oM_i = oM_p * pM_i * local
        R_pre = Rp @ j.R_p
        t_pre = Rp @ j.t_p + tp
        out[i] = (R_pre @ Rl, R_pre @ tl + t_pre)
    return out


# ---------------------------------------------------------------------------
# RNEA
# ---------------------------------------------------------------------------
def rnea(tree: Tree, q: np.ndarray, v: np.ndarray, a: np.ndarray,
         gravity: np.ndarray = GRAVITY, f_ext: dict[int, np.ndarray] | None = None) -> np.ndarray:
    """逆动力学：给定 q, v, a 求力矩 tau（长度 nv）。

    f_ext: {关节下标: 6D 外力 [f; n]}，表达在该关节坐标系，可选。
    """
    q = np.asarray(q, dtype=float)
    v = np.asarray(v, dtype=float)
    a = np.asarray(a, dtype=float)

    n = tree.n
    poses = forward_kinematics(tree, q)
    vs = [np.zeros(6) for _ in range(n)]
    acc = [np.zeros(6) for _ in range(n)]
    fs = [np.zeros(6) for _ in range(n)]

    # 基座：用「反向重力」技巧把重力并入惯性力
    acc[0] = np.r_[-gravity, np.zeros(3)]

    for i, j in enumerate(tree.joints):
        if j.parent < 0:
            continue
        Rp, tp = poses[j.parent]
        Ri, ti = poses[i]
        # iX_p：父系 -> 本体系
        R_pi = Ri.T @ Rp
        t_pi = Ri.T @ (tp - ti)
        X = motion_transform(R_pi, t_pi)

        _, _, S = _local_transform(j, q)
        qd = v[j.idx_v: j.idx_v + j.nv]
        qdd = a[j.idx_v: j.idx_v + j.nv]
        vJ = S @ qd
        vs[i] = X @ vs[j.parent] + vJ
        acc[i] = X @ acc[j.parent] + S @ qdd + motion_cross(vs[i]) @ vJ
        I6 = j.inertia6
        fs[i] = I6 @ acc[i] + force_cross(vs[i]) @ (I6 @ vs[i])

    if f_ext:
        for i, fe in f_ext.items():
            fs[i] = fs[i] - np.asarray(fe, dtype=float)

    tau = np.zeros(tree.nv)
    for i in range(n - 1, 0, -1):
        j = tree.joints[i]
        _, _, S = _local_transform(j, q)
        tau[j.idx_v: j.idx_v + j.nv] = S.T @ fs[i]
        if j.parent > 0:
            # pX*_i = (iX_p)^T
            Rp, tp = poses[j.parent]
            Ri, ti = poses[i]
            R_pi = Ri.T @ Rp
            t_pi = Ri.T @ (tp - ti)
            fs[j.parent] = fs[j.parent] + motion_transform(R_pi, t_pi).T @ fs[i]

    return tau


def mass_matrix_via_rnea(tree: Tree, q: np.ndarray, gravity: np.ndarray = GRAVITY) -> np.ndarray:
    """用 RNEA 的列构造质量矩阵：M[:, i] = rnea(q, 0, e_i) - rnea(q, 0, 0)。"""
    n = tree.nv
    v0 = np.zeros(n)
    base = rnea(tree, q, v0, v0, gravity)
    M = np.zeros((n, n))
    e = np.zeros(n)
    for i in range(n):
        e[i] = 1.0
        M[:, i] = rnea(tree, q, v0, e, gravity) - base
        e[i] = 0.0
    return M


def gravity_torque(tree: Tree, q: np.ndarray, gravity: np.ndarray = GRAVITY) -> np.ndarray:
    z = np.zeros(tree.nv)
    return rnea(tree, q, z, z, gravity)
