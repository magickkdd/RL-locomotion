"""M3 验收：WBC QP 的可行性、约束满足、以及 M q̈ + h = Sᵀτ + Jᵀλ。"""

from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest

from rl_locomotion.model import Go2Model
from rl_locomotion.wbc import Wbc, WbcConfig, plant_params_from_mjcf

ROOT = Path(__file__).resolve().parents[1]
MJCF = ROOT / "assets/go2/mjcf/scene.xml"


@pytest.fixture(scope="module")
def setup():
    robot = Go2Model()
    plant = plant_params_from_mjcf(MJCF, robot)
    wbc = Wbc(robot, plant, WbcConfig())
    q = robot.home_q()
    v = np.zeros(robot.nv)
    p_des = np.array(pin.centerOfMass(robot.model, robot.data, q))
    pin.forwardKinematics(robot.model, robot.data, q)
    pin.updateFramePlacements(robot.model, robot.data)
    R_des = np.array(robot.data.oMf[wbc.base_fid].rotation)
    return robot, plant, wbc, q, v, p_des, R_des


def test_qp_feasible_at_stance(setup):
    robot, plant, wbc, q, v, p_des, R_des = setup
    out = wbc.compute(q, v, p_des, R_des, q[robot.leg_q_indices])
    assert out.status == "ok"
    assert np.all(np.isfinite(out.tau))
    assert np.all(np.isfinite(out.lam))


def test_dynamics_equality_holds(setup):
    """M q̈ + h = Sᵀτ + Jᵀλ（用户指定的必验项）。"""
    robot, plant, wbc, q, v, p_des, R_des = setup
    out = wbc.compute(q, v, p_des, R_des, q[robot.leg_q_indices])
    M = wbc.mass_matrix(q)
    h = wbc.bias_force(q, v)
    Jc = wbc.contact_jacobians(q)
    lhs = M @ out.qdd + h
    rhs = wbc.S @ out.tau + Jc.T @ out.lam.reshape(-1)
    assert np.linalg.norm(lhs - rhs) < 1e-3, np.linalg.norm(lhs - rhs)


def test_rigid_contact_constraint(setup):
    robot, plant, wbc, q, v, p_des, R_des = setup
    out = wbc.compute(q, v, p_des, R_des, q[robot.leg_q_indices])
    Jc = wbc.contact_jacobians(q)
    slip = Jc @ out.qdd + wbc.contact_jdot_v(q, v)
    assert np.linalg.norm(slip) < 1e-3


def test_friction_cone_and_min_normal_force(setup):
    robot, plant, wbc, q, v, p_des, R_des = setup
    out = wbc.compute(q, v, p_des, R_des, q[robot.leg_q_indices])
    for k in range(4):
        assert np.all(wbc.cone @ out.lam[k] <= 1e-6), f"foot {k} 违反摩擦锥"
        assert out.lam[k, 2] >= wbc.cfg.lam_min - 1e-6


def test_torque_within_mjcf_limits(setup):
    robot, plant, wbc, q, v, p_des, R_des = setup
    out = wbc.compute(q, v, p_des, R_des, q[robot.leg_q_indices])
    assert np.all(out.tau >= plant.tau_min - 1e-6)
    assert np.all(out.tau <= plant.tau_max + 1e-6)


def test_gravity_feedforward_uses_mjcf_mass(setup):
    """λz 合计必须等于 MJCF 体重 149.2 N，而不是 Pinocchio 的 157.9 N。"""
    robot, plant, wbc, q, v, p_des, R_des = setup
    out = wbc.compute(q, v, p_des, R_des, q[robot.leg_q_indices])
    total = out.lam[:, 2].sum()
    assert total == pytest.approx(plant.mass * 9.81, abs=0.5), total
    assert plant.mass * 9.81 == pytest.approx(149.17, abs=0.2)


def test_armature_and_damping_in_model(setup):
    robot, plant, wbc, q, v, p_des, R_des = setup
    M = wbc.mass_matrix(q)
    M_pin = np.array(pin.crba(robot.model, robot.data, q))
    dM = np.diag(M - M_pin)
    # 关节自由度上的差 = armature，其余为 0
    assert np.allclose(dM[robot.leg_v_indices], plant.armature, atol=1e-12)
    mask = np.ones(robot.nv, dtype=bool)
    mask[robot.leg_v_indices] = False
    assert np.allclose(dM[mask], 0.0, atol=1e-12)

    v_test = np.zeros(robot.nv)
    v_test[robot.leg_v_indices] = 1.0
    h = wbc.bias_force(q, v_test)
    h_nodamp = np.array(pin.nle(robot.model, robot.data, q, v_test))
    h_nodamp += wbc.com_jacobian(q).T @ wbc.delta_g
    assert np.allclose(h[robot.leg_v_indices] - h_nodamp[robot.leg_v_indices],
                       plant.damping, atol=1e-12)


def test_large_com_error_stays_feasible_and_bounded(setup):
    """目标偏 10 cm 时 QP 仍可行、τ 仍限幅（不靠增益硬顶）。"""
    robot, plant, wbc, q, v, p_des, R_des = setup
    p_far = p_des + np.array([0.10, 0.0, 0.0])
    out = wbc.compute(q, v, p_far, R_des, q[robot.leg_q_indices])
    assert out.status == "ok"
    assert np.abs(out.tau).max() <= plant.tau_max.max() + 1e-6


def test_solve_time_budget(setup):
    """500 Hz 预算：稳态下热启动求解 p99 应远小于 2 ms。"""
    robot, plant, wbc, q, v, p_des, R_des = setup
    for _ in range(5):
        wbc.compute(q, v, p_des, R_des, q[robot.leg_q_indices])
    ts = np.array([wbc.compute(q, v, p_des, R_des, q[robot.leg_q_indices]).solve_ms
                   for _ in range(100)])
    print(f"\n[WBC] 稳态求解 mean={ts.mean():.3f} ms, p99={np.percentile(ts,99):.3f} ms")
    assert np.percentile(ts, 99) < 2.0
