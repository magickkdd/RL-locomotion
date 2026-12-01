"""M1 验收：摩擦锥线性化 + 四足力分配 QP。"""

import numpy as np
import pytest

from rl_locomotion.model import STAND_HEIGHT, Go2Model
from rl_locomotion.qp import distribute_forces, friction_cone_rows


@pytest.fixture(scope="module")
def robot() -> Go2Model:
    return Go2Model()


def test_friction_cone_rows_square_pyramid():
    mu = 0.6
    A = friction_cone_rows(mu, n_sides=4)
    assert A.shape == (4, 3)
    # |fx| <= mu/sqrt(2) fz
    c = mu / np.sqrt(2.0)
    f_ok = np.array([0.9 * c, 0.0, 1.0])
    f_bad = np.array([1.1 * c, 0.0, 1.0])
    assert np.all(A @ f_ok <= 1e-12)
    assert np.any(A @ f_bad > 0.0)


def test_force_distribution_balances_gravity(robot: Go2Model):
    q = robot.home_q()
    com = robot.com(q)
    feet = robot.foot_positions(q) - com      # 矩参考点 = CoM
    weight = np.array([0.0, 0.0, robot.mass * 9.81])

    res = distribute_forces(feet, weight, total_moment=np.zeros(3), mu=0.6)
    assert res.status == "ok"
    # OSQP 精度上限：相对残差 1e-6 量级（绝对约 1e-4 N / 158 N）
    assert np.linalg.norm(res.residual) / np.linalg.norm(weight) < 1e-6
    assert res.cone_violation(0.6) <= 1e-6
    assert np.all(res.forces[:, 2] >= 0.5 - 1e-9)
    # 总力 == 重力（绝对容差 1e-3 N = 相对 ~6e-6，与 OSQP 精度匹配）
    assert np.allclose(res.forces.sum(axis=0), weight, atol=1e-3)
    assert np.allclose(com[2], STAND_HEIGHT, atol=0.2)


def test_force_distribution_respects_friction_limit(robot: Go2Model):
    """把摩擦系数压到很小并要求一个很大的横向力 -> 解必须贴着锥边界，残差变大。"""
    q = robot.home_q()
    feet = robot.foot_positions(q) - robot.com(q)
    f_des = np.array([[200.0, 0.0, robot.mass * 9.81][0], 0.0, robot.mass * 9.81])

    loose = distribute_forces(feet, f_des, mu=1.0)
    tight = distribute_forces(feet, f_des, mu=0.05)

    assert loose.status == "ok" and tight.status == "ok"
    assert loose.cone_violation(1.0) <= 1e-6
    assert tight.cone_violation(0.05) <= 1e-6
    assert np.linalg.norm(loose.residual) < np.linalg.norm(tight.residual) + 1e-3


def test_force_distribution_solve_time(robot: Go2Model):
    """记录 OSQP 在这个 12 变量 QP 上的耗时（仅作性能基线，不做硬性断言）。"""
    q = robot.home_q()
    feet = robot.foot_positions(q) - robot.com(q)
    w = np.array([0.0, 0.0, robot.mass * 9.81])
    res = distribute_forces(feet, w, mu=0.6)
    print(f"\n[baseline] 12 变量力分配 QP: {res.solve_ms:.3f} ms")
    assert res.solve_ms < 100.0
