# legacy/ —— 自研控制实现（已停用，仅保留历史）

M0–M4 期间从零实现的 WBC/MPC/步态/控制器。M5 起改为复用上游
`silvery107/rl-mpc-locomotion`（Cheetah 风格 MPC + FSM + PPO 调权），
这些文件不再被任何入口引用，保留以便追溯与对比。

- `src/rl_locomotion/*.py`：手写 RNEA、SRBD、WBC、凸 MPC、trot FSM
- `scripts/`：M0–M3 的验收脚本与 M3 录像脚本
- `tests/`：对应数值测试（依赖已移入的文件，故一并归档）
- `docs/`：M1–M3 的手推提纲

保留在主线上的：`src/rl_locomotion/model.py`（Pinocchio 封装）、`assets/go2/`、`env/setup.sh`。
