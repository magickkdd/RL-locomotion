"""Go2 浮动基座模型封装（M1）。

约定：
    关节顺序（本项目内部统一）FR, FL, RR, RL × (hip, thigh, calf)
    四元数顺序 (x, y, z, w) —— Pinocchio 约定
    腿目标姿态 [0, 0.9, -1.8]（menagerie home 关键帧）

本模块只做「薄封装 + 命名与索引统一」，不实现动力学算法：
    - Pinocchio 路径：rnea / aba / crba / com / jacobian
    - 手写路径：dynamics_scratch.rnea（用于交叉验证）
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URDF = ROOT / "assets/go2/urdf/urdf/go2_description.urdf"

SIDES = ("FR", "FL", "RR", "RL")
LEG_SUFFIXES = ("hip", "thigh", "calf")
LEG_JOINTS = tuple(f"{s}_{k}_joint" for s in SIDES for k in LEG_SUFFIXES)
FOOT_FRAMES = tuple(f"{s}_foot" for s in SIDES)
STAND_JOINTS = np.array([0.0, 0.9, -1.8] * 4)
STAND_HEIGHT = 0.27


class Go2Model:
    """四足浮动基座模型：q = [p(3), quat(4), 12 关节角]，v = [v(3), w(3), 12 关节速度]。"""

    def __init__(self, urdf: str | Path = DEFAULT_URDF):
        self.urdf = Path(urdf)
        if not self.urdf.exists():
            raise FileNotFoundError(f"找不到 URDF: {self.urdf}（先跑 env/setup_assets.sh）")
        self.model = pin.buildModelFromUrdf(str(self.urdf), pin.JointModelFreeFlyer())
        self.data = self.model.createData()
        self.nq = self.model.nq
        self.nv = self.model.nv
        self.njoints = self.model.njoints

        self._jidx = {n: self.model.getJointId(n) for n in LEG_JOINTS}
        self._qadr = np.array([self.model.joints[self._jidx[n]].idx_q for n in LEG_JOINTS])
        self._vadr = np.array([self.model.joints[self._jidx[n]].idx_v for n in LEG_JOINTS])
        self._fid = {n: self.model.getFrameId(n) for n in FOOT_FRAMES}

    # ---- 索引与命名（顺序统一为 LEG_JOINTS = FR,FL,RR,RL × hip,thigh,calf）----
    @property
    def leg_joint_names(self) -> tuple[str, ...]:
        return LEG_JOINTS

    @property
    def leg_q_indices(self) -> np.ndarray:
        return self._qadr.copy()

    @property
    def leg_v_indices(self) -> np.ndarray:
        return self._vadr.copy()

    # ---- 基本的量 --------------------------------------------------------
    @property
    def mass(self) -> float:
        return float(pin.computeTotalMass(self.model))

    def home_q(self, height: float = STAND_HEIGHT) -> np.ndarray:
        q = pin.neutral(self.model)
        q[2] = height
        q[3:7] = [0.0, 0.0, 0.0, 1.0]
        q[self._qadr] = STAND_JOINTS
        return q

    def neutral_q(self) -> np.ndarray:
        return pin.neutral(self.model)

    def leg_q(self, q: np.ndarray) -> np.ndarray:
        return q[self._qadr]

    def base_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(p, quat) —— quat 为 (x, y, z, w)。"""
        return q[:3].copy(), q[3:7].copy()

    # ---- 运动学 ----------------------------------------------------------
    def fk(self, q: np.ndarray) -> dict[str, np.ndarray]:
        """四足位置（世界系），单位 m。"""
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return {s: self.data.oMf[self._fid[f"{s}_foot"]].translation.copy() for s in SIDES}

    def foot_jacobian(self, q: np.ndarray, side: str) -> np.ndarray:
        """足端 6x18 雅可比（世界对齐，表达在世界系原点）。"""
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        J = pin.getFrameJacobian(
            self.model, self.data, self._fid[f"{side}_foot"], pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )
        return np.array(J, dtype=float)

    def com(self, q: np.ndarray) -> np.ndarray:
        return np.array(pin.centerOfMass(self.model, self.data, q), dtype=float)

    def foot_positions(self, q: np.ndarray) -> np.ndarray:
        fk = self.fk(q)
        return np.array([fk[s] for s in SIDES])

    # ---- 动力学（Pinocchio 路径） -----------------------------------------
    def rnea(self, q: np.ndarray, v: np.ndarray, a: np.ndarray) -> np.ndarray:
        return np.array(pin.rnea(self.model, self.data, q, v, a), dtype=float)

    def aba(self, q: np.ndarray, v: np.ndarray, tau: np.ndarray) -> np.ndarray:
        return np.array(pin.aba(self.model, self.data, q, v, tau), dtype=float)

    def crba(self, q: np.ndarray) -> np.ndarray:
        M = pin.crba(self.model, self.data, q)
        return np.array(M, dtype=float)

    def nle(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.array(pin.nonLinearEffects(self.model, self.data, q, v), dtype=float)

    # ---- 随机测试构型 ----------------------------------------------------
    def random_config(self, seed: int = 0, height: float = STAND_HEIGHT) -> tuple[np.ndarray, np.ndarray]:
        """非退化构型：关节角两两不同、远离奇异（用于 FK/RNEA 验收）。

        注意：不能取全零或对称构型——对称会让「接线错误」被掩盖
        （M0 的 PD 诊断就吃过这个亏）。
        """
        rng = np.random.default_rng(seed)
        q = pin.neutral(self.model)
        q[0:3] = rng.uniform(-0.1, 0.1, 3)
        q[2] = height
        q[3:7] = [0.0, 0.0, 0.0, 1.0]
        # 在关节限位内取互不相同的值
        lo = np.array([-0.8, -0.6, -2.6] * 4)
        hi = np.array([0.8, 2.5, -0.9] * 4)
        q[self._qadr] = rng.uniform(lo, hi)
        v = rng.normal(0.0, 0.5, self.nv)
        return q, v

    def assert_non_degenerate(self, q: np.ndarray, min_cross_leg_std: float = 0.05,
                              min_knee_open_deg: float = 10.0) -> None:
        """非退化构型的判据（目的是让「接线错误」无法被对称性掩盖）：

        1) 四个腿的关节角不能完全一致（否则腿序错误检测不出来）
        2) 每条腿膝关节不能接近伸直（接近奇异）
        3) 每条腿足端雅可比最小奇异值不能过小
        """
        qq = self.leg_q(q).reshape(4, 3)
        if float(np.max(np.std(qq, axis=0))) < min_cross_leg_std:
            raise ValueError("四条腿的关节角几乎一致（退化构型，掩盖腿序错误）")
        knee = np.abs(qq[:, 1] - qq[:, 2])
        if float(np.min(knee)) < np.deg2rad(min_knee_open_deg):
            raise ValueError(f"膝关节接近伸直: {np.rad2deg(knee).round(1).tolist()}")
        for side in SIDES:
            J = self.foot_jacobian(q, side)[:3, 6:]
            if np.linalg.svd(J, compute_uv=False).min() < 1e-3:
                raise ValueError(f"{side} 腿接近奇异构型")
