"""M4 验收：SRBD 线性 MPC 的可行性、约束、预测一致性与耗时。"""

from pathlib import Path

import numpy as np
import pytest

from rl_locomotion.gait import GaitConfig, TrotGait
from rl_locomotion.mpc import MpcConfig, SrbdMpc
from rl_locomotion.simplified import srbd_params_from_mjcf

ROOT = Path(__file__).resolve().parents[1]
MJCF = ROOT / "assets/go2/mjcf/scene.xml"


@pytest.fixture(scope="module")
def mpc() -> SrbdMpc:
    return SrbdMpc(srbd_params_from_mjcf(MJCF), MpcConfig())


@pytest.fixture(scope="module")
def gait() -> TrotGait:
    return TrotGait(GaitConfig(period=0.4, duty=0.55))


def test_problem_size(mpc: SrbdMpc):
    assert mpc.nz == 12 * (mpc.N + 1) + 12 * mpc.N
    assert 1000 <= mpc.nz <= 2500, "变量数应在千级"
    assert mpc.cfg.span >= 1.5 * 0.4 - 1e-9, "horizon 需覆盖 ≥1.5 个步态周期"


def test_solve_feasible_and_constraints(mpc: SrbdMpc, gait: TrotGait):
    contact = gait.contact_plan(0.0, mpc.N, mpc.cfg.dt)
    r = mpc.solve(np.zeros(12), contact, v_cmd=1.0)
    assert r.status == "ok"

    # 摆动腿力必须为 0
    swing = ~contact
    assert np.all(np.abs(r.forces_seq[swing]) < 1e-4)   # 摆动腿力≈0（OSQP 容差内）

    # 支撑腿：摩擦锥 + 法向力范围
    for k in range(0, mpc.N, 7):
        for i in range(4):
            if contact[k, i]:
                f = r.forces_seq[k, i]
                # 容差由 OSQP eps=1e-3（力已按 mg/4 归一化）决定，实测锥界残差 ~0.12
                assert np.max(mpc.cone @ f) <= 0.2
                assert mpc.cfg.fz_min - 0.05 <= f[2] <= mpc.cfg.fz_max + 0.05


def test_prediction_is_dynamically_consistent(mpc: SrbdMpc, gait: TrotGait):
    contact = gait.contact_plan(0.0, mpc.N, mpc.cfg.dt)
    x0 = np.r_[np.zeros(3), np.zeros(3), [0.1, 0, 0], np.zeros(3)]
    r = mpc.solve(x0, contact, v_cmd=1.0)
    assert r.status == "ok"
    assert np.allclose(r.pred[0], x0, atol=1e-4), "x0 必须固定"

    worst = 0.0
    for k in range(mpc.N):
        x_next = mpc.Ad @ r.pred[k] + mpc.Bd @ r.forces_seq[k].reshape(-1) + mpc.c
        worst = max(worst, np.linalg.norm(x_next - r.pred[k + 1]))
    assert worst < 1e-3, f"预测轨迹不满足线性动力学: {worst:.2e}"


def test_velocity_tracking_reference(mpc: SrbdMpc, gait: TrotGait):
    contact = gait.contact_plan(0.0, mpc.N, mpc.cfg.dt)
    r = mpc.solve(np.zeros(12), contact, v_cmd=1.0)
    assert abs(r.pred[-1, 6] - 1.0) < 0.05
    assert abs(r.pred[-1, 8]) < 0.1


def test_force_magnitude_reasonable(mpc: SrbdMpc, gait: TrotGait):
    """总竖直力应接近体重（不能靠 8×mg/4 的饱和力硬顶）。"""
    contact = gait.contact_plan(0.0, mpc.N, mpc.cfg.dt)
    r = mpc.solve(np.zeros(12), contact, v_cmd=1.0)
    total = r.forces_seq[:20, :, 2].sum(axis=1)
    mg = 15.206 * 9.81
    assert 0.7 * mg < float(np.mean(total)) < 1.6 * mg, total.round(0)


def test_update_configuration_changes_model(mpc: SrbdMpc, gait: TrotGait):
    contact = gait.contact_plan(0.0, mpc.N, mpc.cfg.dt)
    Bd0 = mpc.Bd.copy()
    arms = mpc.params.foot_arms.copy()
    arms[0] += [0.08, 0.0, -0.10]
    mpc.update_configuration(arms)
    assert not np.allclose(Bd0, mpc.Bd), "换构型后 B 必须变化"
    r = mpc.solve(np.zeros(12), contact, v_cmd=0.0)
    assert r.status == "ok"


def test_solve_time_budget(mpc: SrbdMpc, gait: TrotGait):
    contact = gait.contact_plan(0.0, mpc.N, mpc.cfg.dt)
    for _ in range(3):
        mpc.solve(np.zeros(12), contact, 1.0)
    ts = []
    for i in range(10):
        ts.append(mpc.solve(np.zeros(12), gait.contact_plan(0.02 * i, mpc.N, mpc.cfg.dt), 1.0).solve_ms)
    p99 = float(np.percentile(ts, 99))
    print(f"\n[MPC] 稳态求解 mean={np.mean(ts):.1f} ms, p99={p99:.1f} ms, nz={mpc.nz}")
    assert p99 < 20.0, "MPC p99 必须 <20 ms（停止条件）"
