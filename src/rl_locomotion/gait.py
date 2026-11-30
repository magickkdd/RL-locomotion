"""M4：trot 步态 FSM。

结构参考：
    · Raibert 1986（对角步态 / 相位参数化）
    · Bellicoso 2018 ANYmal 步态管理（相位 + 占空比）
    · OCS2 legged_robot 的 ModeSchedule（时间-接触序列）
只搬参数化方式，代码自写。

约定：
    腿顺序 = SIDES = ("FR", "FL", "RR", "RL")
    trot 对角组：{FR, RL} 同相，{FL, RR} 同相，两组相差 0.5 相位。
    phase ∈ [0,1)；phase < duty 为支撑（stance），否则摆动（swing）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SIDES = ("FR", "FL", "RR", "RL")
# trot：FR 与 RL 同相；FL 与 RR 同相且落后半周期
TROT_OFFSETS = (0.0, 0.5, 0.5, 0.0)


@dataclass
class GaitConfig:
    period: float = 0.40          # 步态周期 [s]（2.5 Hz）
    duty: float = 0.5             # 支撑相占比；trot 取 0.5（任意时刻两腿支撑）
    phase_offsets: tuple[float, ...] = field(default_factory=lambda: TROT_OFFSETS)

    def __post_init__(self):
        if not (0.0 < self.duty < 1.0):
            raise ValueError("duty 必须在 (0,1)")
        if self.period <= 0.0:
            raise ValueError("period 必须为正")
        if len(self.phase_offsets) != 4:
            raise ValueError("phase_offsets 必须是 4 个")

    @property
    def swing_time(self) -> float:
        return (1.0 - self.duty) * self.period

    @property
    def stance_time(self) -> float:
        return self.duty * self.period


class TrotGait:
    def __init__(self, cfg: GaitConfig | None = None):
        self.cfg = cfg or GaitConfig()
        self.offsets = np.asarray(self.cfg.phase_offsets, dtype=float)

    def phases(self, t: float) -> np.ndarray:
        return np.mod(t / self.cfg.period + self.offsets, 1.0)

    def stance(self, t: float) -> np.ndarray:
        return self.phases(t) < self.cfg.duty

    def contact_plan(self, t0: float, n: int, dt: float) -> np.ndarray:
        """未来 n 步（步长 dt）的接触计划，(n,4) bool。"""
        t = t0 + dt * np.arange(n)
        ph = np.mod(t[:, None] / self.cfg.period + self.offsets[None, :], 1.0)
        return ph < self.cfg.duty

    def swing_progress(self, t: float) -> np.ndarray:
        """摆动腿的归一化进度 s ∈ [0,1]；支撑腿返回 nan。"""
        ph = self.phases(t)
        s = (ph - self.cfg.duty) / (1.0 - self.cfg.duty)
        return np.where(ph < self.cfg.duty, np.nan, np.clip(s, 0.0, 1.0))

    def leg_phase(self, t: float, side: str) -> float:
        return float(self.phases(t)[SIDES.index(side)])
