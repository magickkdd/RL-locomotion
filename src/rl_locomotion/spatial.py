import numpy as np

Array = np.ndarray


def skew(v: Array) -> Array:
    """3 维向量 -> 3x3 反对称矩阵（v×）。"""
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


def motion_transform(R: Array, t: Array) -> Array:
    """运动向量（linear-first）的 6x6 坐标变换 B_X_A。

    约定：motion = [v_lin; w_ang]（Pinocchio 约定，非 Featherstone 书上的
    angular-first）。若 p_B = R p_A + t，则
        w_B = R w_A
        v_B = R v_A + t × (R w_A)
    """
    return np.block([
        [R, skew(t) @ R],
        [np.zeros((3, 3)), R],
    ])


def force_transform(R: Array, t: Array) -> Array:
    """力向量（linear-first）的 6x6 坐标变换 B_X*_A。

    force = [f; n]（先力后力矩）。在同一 (R, t) 下：
        f_B = R f_A
        n_B = R n_A + t × (R f_A)
    """
    return np.block([
        [R, np.zeros((3, 3))],
        [skew(t) @ R, R],
    ])


def motion_cross(v: Array) -> Array:
    """v × (·) 的 6x6 矩阵，v = [v_lin; w_ang]（linear-first）。"""
    vl, w = v[:3], v[3:]
    return np.block([
        [skew(w), skew(vl)],
        [np.zeros((3, 3)), skew(w)],
    ])


def force_cross(v: Array) -> Array:
    """v ×* (·) 的 6x6 矩阵，用于力向量 [f; n]（linear-first）。"""
    vl, w = v[:3], v[3:]
    return np.block([
        [skew(w), np.zeros((3, 3))],
        [skew(vl), skew(w)],
    ])


def spatial_inertia(mass: float, com: Array, inertia_at_com: Array) -> Array:
    """空间惯量 6x6（linear-first）：I = [[m I, -m c×], [m c×, I_c + m(c·c I - c c^T)]].

    com c 与惯性 I_c 均在同一坐标系（关节坐标系）下表达。
    """
    c = np.asarray(com, dtype=float)
    Ic = np.asarray(inertia_at_com, dtype=float)
    m = float(mass)
    C = skew(c)
    mI = m * np.eye(3)
    # 平行轴定理：把 I_c 从质心平移到关节原点
    I_o = Ic + m * (c @ c * np.eye(3) - np.outer(c, c))
    return np.block([
        [mI, -m * C],
        [m * C, I_o],
    ])
