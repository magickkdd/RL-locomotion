"""M1 验收：手写空间代数 / FK / RNEA / 质量矩阵 vs Pinocchio oracle。

阈值来自项目计划：
    FK    绝对误差 < 1e-9 m（同时报相对误差）
    RNEA  相对误差 < 1e-8
    M     相对误差 < 1e-8
    ABA   与 RNEA 互验
"""

import numpy as np
import pinocchio as pin
import pytest

from rl_locomotion import dynamics_scratch as ds
from rl_locomotion.model import SIDES, STAND_HEIGHT, STAND_JOINTS, Go2Model


@pytest.fixture(scope="module")
def robot() -> Go2Model:
    return Go2Model()


@pytest.fixture(scope="module")
def tree(robot: Go2Model) -> ds.Tree:
    return ds.tree_from_pinocchio(robot.model)


def rel_err(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


# ---------------------------------------------------------------------------
# 空间代数
# ---------------------------------------------------------------------------
def test_motion_and_force_transform_match_pinocchio():
    rng = np.random.default_rng(1)
    for _ in range(20):
        R = pin.exp3(rng.normal(size=3))
        t = rng.normal(size=3)
        M = pin.SE3(R, t)
        v = pin.Motion(rng.normal(size=6))
        f = pin.Force(rng.normal(size=6))

        mine_v = ds.motion_transform(R, t) @ np.r_[v.linear, v.angular]
        assert np.allclose(mine_v, M.act(v).vector, atol=1e-12)

        mine_f = ds.force_transform(R, t) @ np.r_[f.linear, f.angular]
        assert np.allclose(mine_f, M.act(f).vector, atol=1e-12)


def test_cross_products_match_pinocchio():
    rng = np.random.default_rng(2)
    for _ in range(20):
        v = pin.Motion(rng.normal(size=6))
        m = pin.Motion(rng.normal(size=6))
        f = pin.Force(rng.normal(size=6))
        mv = np.r_[v.linear, v.angular]

        cross_m = pin.Motion.cross(v, m).vector
        assert np.allclose(ds.motion_cross(mv) @ np.r_[m.linear, m.angular], cross_m, atol=1e-12)

        cross_f = v.cross(f).vector   # Pinocchio 4.x：力叉乘只有实例方法 v.cross(f)
        assert np.allclose(ds.force_cross(mv) @ np.r_[f.linear, f.angular], cross_f, atol=1e-12)


def test_spatial_inertia_kinetic_energy():
    """用动能 0.5 vᵀI v 校验空间惯量矩阵（比逐元素比更抗符号错误）。"""
    rng = np.random.default_rng(3)
    for _ in range(20):
        mass = float(rng.uniform(0.2, 5.0))
        com = rng.normal(size=3) * 0.1
        Ic = np.eye(3) * rng.uniform(0.01, 0.2) + 0.01 * np.outer(com, com)
        I6 = ds.spatial_inertia(mass, com, Ic)
        v = pin.Motion(rng.normal(size=6))
        inertia = pin.Inertia(mass, com, Ic)
        e_pin = 0.5 * v.vector @ inertia.matrix() @ v.vector
        e_mine = 0.5 * v.vector @ I6 @ v.vector
        assert e_mine == pytest.approx(e_pin, rel=1e-10, abs=1e-10)


# ---------------------------------------------------------------------------
# 前向运动学
# ---------------------------------------------------------------------------
def test_fk_matches_pinocchio(robot: Go2Model, tree: ds.Tree):
    q, _ = robot.random_config(seed=7)
    robot.assert_non_degenerate(q)

    poses = ds.forward_kinematics(tree, q)
    pin.forwardKinematics(robot.model, robot.data, q)
    errs = []
    for i in range(tree.n):
        Rp, tp = poses[i]
        Mp = robot.data.oMi[i]
        errs.append(np.linalg.norm(Rp - np.array(Mp.rotation)))
        errs.append(np.linalg.norm(tp - np.array(Mp.translation)))
    assert max(errs) < 1e-9, f"FK 绝对误差过大: {max(errs):.3e}"


def test_fk_leg_length_analytic(robot: Go2Model):
    """与解析链长对照（单位 m）。

    home 构型 thigh=0.9, calf=-1.8（相对），两段各 0.213 m，绕 y 轴：
        z = h - 2*0.213*cos(0.9) ≈ h - 0.2648
        x = -0.213*sin(0.9) - 0.213*sin(0.9-1.8) = 0
        |y| = 0.0465 + 0.0955 = 0.142
    """
    L, th = 0.213, 0.9
    q = robot.home_q()
    feet = robot.foot_positions(q)
    for side, p in zip(SIDES, feet):
        assert p[2] == pytest.approx(STAND_HEIGHT - 2 * L * np.cos(th), abs=1e-9), side
        # 髋关节相对机身（base）的安装位置：前后 ±0.1934，左右 ±0.142
        assert abs(p[0]) == pytest.approx(0.1934, abs=1e-9), side
        assert abs(p[1]) == pytest.approx(0.142, abs=1e-9), side


def test_fk_straight_leg(robot: Go2Model):
    """关节全零 = 腿完全伸直，足端应在机身下方 2×0.213 m。"""
    q = robot.home_q()
    q[robot._qadr] = 0.0
    for side, p in zip(SIDES, robot.foot_positions(q)):
        assert p[2] == pytest.approx(STAND_HEIGHT - 2 * 0.213, abs=1e-9), side


def test_foot_positions_vs_pinocchio_frames(robot: Go2Model):
    q, _ = robot.random_config(seed=11)
    mine = robot.foot_positions(q)
    pin.forwardKinematics(robot.model, robot.data, q)
    pin.updateFramePlacements(robot.model, robot.data)
    for k, side in enumerate(SIDES):
        ref = robot.data.oMf[robot.model.getFrameId(f"{side}_foot")].translation
        assert np.allclose(mine[k], ref, atol=1e-9)


# ---------------------------------------------------------------------------
# 逆动力学 / 正动力学
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_rnea_matches_pinocchio(robot: Go2Model, tree: ds.Tree, seed: int):
    q, v = robot.random_config(seed=seed)
    rng = np.random.default_rng(100 + seed)
    a = rng.normal(0.0, 1.5, robot.nv)

    mine = ds.rnea(tree, q, v, a)
    ref = robot.rnea(q, v, a)
    assert rel_err(mine, ref) < 1e-8, f"seed={seed} rel_err={rel_err(mine, ref):.3e}"


def test_rnea_gravity_only(robot: Go2Model, tree: ds.Tree):
    q, _ = robot.random_config(seed=5)
    z = np.zeros(robot.nv)
    mine = ds.rnea(tree, q, z, z)
    assert np.allclose(mine, robot.nle(q, z), atol=1e-9)


def test_mass_matrix_via_rnea_matches_crba(robot: Go2Model, tree: ds.Tree):
    q, _ = robot.random_config(seed=9)
    M_mine = ds.mass_matrix_via_rnea(tree, q)
    M_ref = robot.crba(q)
    assert rel_err(M_mine, M_ref) < 1e-8
    assert np.allclose(M_mine, M_mine.T, atol=1e-8), "M 必须对称"
    assert np.min(np.linalg.eigvalsh(0.5 * (M_mine + M_mine.T))) > 0.0, "M 必须正定"


def test_aba_rnea_roundtrip(robot: Go2Model):
    q, v = robot.random_config(seed=13)
    rng = np.random.default_rng(14)
    a = rng.normal(0.0, 1.0, robot.nv)
    tau = robot.rnea(q, v, a)
    a_back = robot.aba(q, v, tau)
    assert np.allclose(a_back, a, atol=1e-9)
