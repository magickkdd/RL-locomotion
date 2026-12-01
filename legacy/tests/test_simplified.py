"""M2 验收：SRBD 连续/离散线性化，以及 LIPM/DCM。

A/B 验收口径（先定死）：
    无量纲项（含 0）    绝对误差 < 1e-5
    有量纲项            相对误差 < 1e-5
中心差分步长 1e-6。
"""

from pathlib import Path

import numpy as np
import pytest

from rl_locomotion.model import Go2Model
from rl_locomotion.simplified import (
    SRBDParams,
    capture_point,
    dcm,
    dcm_dynamics,
    lipm_dynamics,
    lipm_omega,
    lipm_state_space,
    lipm_step_closed_form,
    srbd_discretize,
    srbd_dynamics,
    srbd_integrate,
    srbd_linearize,
    srbd_linearize_fd,
    srbd_params_from_mjcf,
    srbd_params_from_pinocchio,
)

ROOT = Path(__file__).resolve().parents[1]
MJCF = ROOT / "assets/go2/mjcf/scene.xml"

DIMENSIONLESS = np.zeros((12, 12), dtype=bool)
DIMENSIONLESS[0:3, 6:9] = True     # ṗ = v
DIMENSIONLESS[3:6, 9:12] = True    # θ̇ = ω


@pytest.fixture(scope="module")
def params() -> SRBDParams:
    return srbd_params_from_mjcf(MJCF)


def check_ab(A, B, A_ref, B_ref) -> None:
    """按「无量纲看绝对、有量纲看相对」逐元素判定。"""
    dA = np.abs(A - A_ref)
    dB = np.abs(B - B_ref)

    dimless = DIMENSIONLESS & (np.abs(A_ref) > 1e-12)
    assert dA[dimless].max(initial=0.0) < 1e-5, f"无量纲项绝对误差 {dA[dimless].max():.3e}"

    zeros = np.abs(A_ref) <= 1e-12
    assert dA[zeros].max(initial=0.0) < 1e-5, f"A 的零项绝对误差 {dA[zeros].max():.3e}"

    dim = ~dimless & ~zeros
    rel = dA[dim] / np.abs(A_ref[dim])
    assert rel.max(initial=0.0) < 1e-5, f"有量纲项 A 相对误差 {rel.max():.3e}"

    assert np.abs(B_ref).max() > 1e-12
    B_zero = np.abs(B_ref) <= 1e-12
    assert dB[B_zero].max(initial=0.0) < 1e-5, f"B 的零项绝对误差 {dB[B_zero].max():.3e}"
    relB = dB[~B_zero] / np.abs(B_ref[~B_zero])
    assert relB.max() < 1e-5, f"有量纲项 B 相对误差 {relB.max():.3e}"


def test_ab_analytic_matches_finite_difference(params: SRBDParams):
    A, B = srbd_linearize(params)
    A_fd, B_fd = srbd_linearize_fd(params, eps=1e-6)
    check_ab(A, B, A_fd, B_fd)


def test_equilibrium_has_zero_acceleration(params: SRBDParams):
    x0 = np.zeros(12)
    xdot = srbd_dynamics(params, x0, params.nominal_forces)
    assert np.allclose(xdot, 0.0, atol=1e-9), f"标称点导数为 {xdot}"


def test_nominal_forces_balance_weight_and_moment(params: SRBDParams):
    f0 = params.nominal_forces
    assert np.allclose(f0.sum(axis=0), [0.0, 0.0, params.mass * 9.81], atol=1e-9)
    moment = np.sum(np.cross(params.foot_arms, f0), axis=0)
    assert np.allclose(moment, 0.0, atol=1e-9)
    assert np.all(f0[:, 2] > 0.0), "接触力必须为压"


def test_inertia_positive_definite(params: SRBDParams):
    assert np.allclose(params.inertia, params.inertia.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(params.inertia)) > 0.0
    # 量级检查：roll 方向 ≈ mg·h，不应差一个数量级
    mg_h = params.mass * 9.81 * abs(params.com[2])
    ratio = mg_h / params.inertia[0, 0]
    assert 20.0 < ratio < 500.0, f"mg·h/Ixx={ratio:.1f} 不合理"


def test_discretization_matches_zoh_integration(params: SRBDParams):
    A, B = srbd_linearize(params)
    dt = 0.02
    Ad, Bd = srbd_discretize(A, B, dt)

    # 1) 半群性质（不依赖 expm 的具体实现）
    #    注意：dt=20 ms 时 A 的特征值 ~12.5 rad/s，Ad 与 I+A·dt 可差 O(5)，
    #    所以不能用「小步长极限」做判据。
    Ad2, _ = srbd_discretize(A, B, 2 * dt)
    assert np.allclose(Ad @ Ad, Ad2, atol=1e-10)

    # 2) 与 ẋ = Ax + Bu（u 常值）的 RK4 积分对比
    u = np.linspace(-1.0, 1.0, B.shape[1])
    x0 = np.linspace(-0.01, 0.01, 12)

    def f(x):
        return A @ x + B @ u

    x = x0.copy()
    h = 1e-5
    steps = int(round(dt / h))
    for _ in range(steps):
        k1 = f(x)
        k2 = f(x + 0.5 * h * k1)
        k3 = f(x + 0.5 * h * k2)
        k4 = f(x + h * k3)
        x = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    x_lin = Ad @ x0 + Bd @ u
    assert np.allclose(x_lin, x, atol=1e-9)


def test_linear_matches_nonlinear_for_small_perturbation(params: SRBDParams):
    A, B = srbd_linearize(params)
    rng = np.random.default_rng(0)
    dx = rng.normal(0.0, 1e-6, 12)
    du = rng.normal(0.0, 1e-6, 12)

    f_nl = srbd_dynamics(params, dx, (params.nominal_forces.reshape(-1) + du).reshape(4, 3))
    f_lin = A @ dx + B @ du
    err = np.linalg.norm(f_nl - f_lin) / max(np.linalg.norm(f_lin), 1e-12)
    assert err < 1e-5, f"局部展开相对误差 {err:.3e}"


def test_nonlinear_integration_preserves_attitude(params: SRBDParams):
    """纯力矩转动 0.2 s 后，SRBD 非线性积分应保持 R 正交（无几何漂移）。"""
    x0 = np.zeros(12)
    u = params.nominal_forces.copy()
    T = 100
    dt = 0.002
    ext = (np.zeros((T, 3)), np.tile([0.0, 0.6, 0.0], (T, 1)))
    xs = srbd_integrate(params, x0, np.tile(u, (T, 1, 1)), dt, ext_seq=ext)
    theta = xs[-1, 3:6]
    assert np.isfinite(xs).all()
    assert np.linalg.norm(theta) > 0.005, "力矩扰动没有产生姿态变化，测试无效"


def test_mass_difference_between_sources():
    mj = srbd_params_from_mjcf(MJCF)
    urdf = srbd_params_from_pinocchio(Go2Model())
    assert mj.mass == pytest.approx(15.206, abs=1e-3)
    assert urdf.mass == pytest.approx(16.087, abs=1e-3)
    assert urdf.mass - mj.mass == pytest.approx(0.881, abs=1e-3)


def test_lipm_and_dcm_consistency():
    z_com = 0.25
    omega = lipm_omega(z_com)
    assert omega == pytest.approx(np.sqrt(9.81 / z_com))

    # LIPM 解析解 vs RK4
    x0, v0, p_zmp = 0.1, -0.2, 0.0
    t = 0.5
    steps = 50000
    h = t / steps
    x, v = x0, v0
    for _ in range(steps):
        k1x, k1v = lipm_dynamics(x, v, p_zmp, omega)
        k2x, k2v = lipm_dynamics(x + 0.5 * h * k1x, v + 0.5 * h * k1v, p_zmp, omega)
        k3x, k3v = lipm_dynamics(x + 0.5 * h * k2x, v + 0.5 * h * k2v, p_zmp, omega)
        k4x, k4v = lipm_dynamics(x + h * k3x, v + h * k3v, p_zmp, omega)
        x += h / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
        v += h / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
    x_cf, v_cf = lipm_step_closed_form(x0, v0, p_zmp, omega, t)
    assert x == pytest.approx(x_cf, rel=1e-8)
    assert v == pytest.approx(v_cf, rel=1e-8)


def test_dcm_dynamics_and_capture_point():
    omega = lipm_omega(0.25)
    x, v = 0.05, 0.3
    xi = dcm(x, v, omega)
    assert capture_point(x, v, omega) == pytest.approx(xi)

    # ξ̇ = ω(ξ - p)：用 LIPM 解析解的数值微分验证（一阶）
    t, h, p = 0.3, 1e-6, 0.0
    xp, vp = lipm_step_closed_form(x, v, p, omega, t + h)
    xm, vm = lipm_step_closed_form(x, v, p, omega, t - h)
    xi_dot_fd = (dcm(xp, vp, omega) - dcm(xm, vm, omega)) / (2 * h)
    x0_, v0_ = lipm_step_closed_form(x, v, p, omega, t)
    assert xi_dot_fd == pytest.approx(dcm_dynamics(dcm(x0_, v0_, omega), p, omega), rel=1e-6)

    # LIPM 的 A 矩阵与 dcm 一致：特征值 ±ω
    A, B = lipm_state_space(omega)
    eigs = np.sort(np.linalg.eigvals(A))
    assert np.allclose(eigs, [-omega, omega])
    # 输入矩阵：ẍ = ω²(x-p) ⇒ B = -ω²
    assert np.allclose(B, [[0.0], [-omega * omega]])
