"""M4 验收：trot 步态 FSM / 接触计划。"""

import numpy as np
import pytest

from rl_locomotion.gait import GaitConfig, TrotGait


def test_diagonal_pairs_in_phase():
    g = TrotGait(GaitConfig(period=0.4, duty=0.5))
    for t in np.linspace(0, 1.0, 41):
        st = g.stance(t)
        assert st[0] == st[3], "FR 与 RL 必须同相（对角组）"
        assert st[1] == st[2], "FL 与 RR 必须同相（对角组）"
        assert st[0] != st[1], "两组必须反相"


def test_two_legs_in_stance_for_trot_duty_half():
    g = TrotGait(GaitConfig(duty=0.5))
    for t in np.linspace(0, 2.0, 401):
        assert g.stance(t).sum() == 2


def test_duty_has_double_support_window():
    g = TrotGait(GaitConfig(duty=0.55))
    counts = np.array([g.stance(t).sum() for t in np.linspace(0, 1.2, 1201)])
    assert counts.min() == 2 and counts.max() == 4


def test_contact_plan_shape_and_periodicity():
    g = TrotGait(GaitConfig(period=0.4, duty=0.55))
    plan = g.contact_plan(0.1, 50, 0.01)
    assert plan.shape == (50, 4)
    t = np.arange(50) * 0.01
    plan2 = g.contact_plan(0.1 + 0.4, 50, 0.01)
    # 相位恰在 duty 边界上的采样点会因浮点表示不同而翻转，允许极少数边界样本
    assert int((plan != plan2).any(axis=1).sum()) <= 4, "接触计划应以 period 为周期"


def test_swing_progress_monotone():
    g = TrotGait(GaitConfig(duty=0.5))
    # FL 在 t=0 处于摆动（phase 0.5）
    ts = np.linspace(0.0, 0.19, 20)
    s = np.array([g.swing_progress(t)[1] for t in ts])
    assert np.all(np.diff(s) > 0)
    assert s[0] == pytest.approx(0.0, abs=1e-6)


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        GaitConfig(duty=1.0)
    with pytest.raises(ValueError):
        GaitConfig(period=-0.1)
