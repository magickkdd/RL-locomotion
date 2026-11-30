# 路径 A ↔ 本项目映射

大纲路径 A 的 8 章（~14 周）在本仓库里的落点。编号只有一套：M0–M6。

| 大纲章节 | 周 | 章节要解决的问题 | 本项目落点 | 验收（可执行） |
|---|---|---|---|---|
| （前置）环境与资产 | 1 | 能不能把力矩写进仿真并稳住接触 | `env/setup.sh`、`env/setup_assets.sh`、`scripts/00_pd_stand.py` → **M0** | 站立 5 s，稳定段 tilt<15°、四足接触力>1 N |
| 足式/30 Pinocchio 深度精读 | 1–2 | 浮动基座 URDF 加载、FK/ID/FD、解析导数 | `src/rl_locomotion/model.py`（`Go2Model`）→ **M1** | FK 误差 <1e-9 m；RNEA/CRBA/ABA 交叉一致 |
| 足式/50 空间向量与浮动基座动力学 | 2–4 | Plücker 坐标、RNEA/CRBA/ABA 的 O(n) 递推、质心动力学 | `src/rl_locomotion/spatial.py` + `dynamics_scratch.py` → **M1** | 手写 RNEA vs `pin.rnea` 相对 <1e-8；用 RNEA 列构造 M vs `pin.crba` <1e-8 |
| 足式/60 QP/NLP 建模 | 4–5 | QP 标准形、KKT、稀疏/热启动、求解器选型 | `src/rl_locomotion/qp.py`（摩擦锥线性化 + 12 变量力分配，OSQP）→ **M1** | 力旋量残差（相对）≤1e-6；锥违反 ≤1e-6；记录耗时 |
| 足式/70 腿足简化模型理论 | 6–7 | LIPM/DCM/ZMP/SRBD/SLIP、线性化与离散化 | `src/rl_locomotion/simplified.py` → **M2** | A/B 差分 <1e-5；0.5 s 开环 pos<5 cm/att<5°（50 Hz 姿态未达标，已归因） |
| 足式/90 WBC 分层优化与 TSID | 8–9.5 | WBC QP：(q̈, τ, λ)、动力学等式、硬接触、摩擦锥 | `src/rl_locomotion/wbc.py` + `scripts/03_stand_wbc.py` → **M3** | 站立 30 s、CoM max 0.08 cm、tilt 1.18°、τ≤7.9 N·m、QP p99 0.36 ms |
| 足式/110 OCS2 完整栈与双线程 MPC | 10–12 | SQP-RTI、HPIPM、双线程 policy 插值、代价设计 | `src/rl_locomotion/mpc.py` + `gait.py` + `controller.py` → **M4**；OCS2 部分见下 | 平地 trot 1 m/s 持续 30 s（降级：0.3 m/s 10 s） |
| 足式/190 腿足 RL 训练栈 | 12.5–13.5 | PPO、观测/动作空间、reward 分项、域随机化 | `src/rl_locomotion/rl/` → **M5** | 256 env 跑通训练→导出→推理；C++/Python 逐项对齐 <1e-4 |
| 足式/240 legged_control 精读 | 13.5–14 | MPC→WBC→硬件的数据流、FSM、实时安全 | `docs/notes/legged_control.md` + `cpp/` → **M5/M6** | 代码结构笔记 + 与自研栈的逐模块对照表 |

## 与大纲的偏差（有意为之，先记录再执行）

| 大纲要求 | 本机现实 | 本项目做法 | 影响 |
|---|---|---|---|
| OCS2 完整栈实时部署 | 7.8 GB 内存，全量编译有 OOM 风险；无真机 | 自研凸 MPC 打通 trot；OCS2 只读源码（`SystemDynamics`/`CostFunction`/双线程 policy 插值），写架构对照 | 能理解架构，不能声称「跑过 OCS2」 |
| IsaacLab GPU 并行训练 | RTX 3050 4 GB | MuJoCo MJX 小规模（256 env 起步）；不可行则 CPU PPO，文档标注「小规模验证」 | 训练规模小，结论不外推到收敛质量 |
| 1 kHz 硬实时 + Go2 真机 | WSL2 无 PREEMPT_RT、无硬件 | 只做「无堆分配控制环」的代码约束 + 概念笔记 | 路径 A 不含 Part IV，不作为阻塞 |
| C++ 全栈 | — | M5 用 LibTorch/ONNX 做推理闭环，与 Python 逐项对齐 | 对标章节 200 的部署要点 |

## 大纲练习在本仓库的对应

| 大纲练习 | 本项目位置 |
|---|---|
| 30 章：`double` 与 `AD<double>` 双标量实例化 | M1 只做 `double`；AD 的等价物是「手写 RNEA vs 解析导数」的交叉验证 |
| 50 章：手推 2-link 浮动基座 M,h | `docs/notes/m1.md` 习题 1（手推），数值验证用 `tests/test_m1_dynamics.py` |
| 50 章：不用 Pinocchio 实现最简 RNEA | `src/rl_locomotion/dynamics_scratch.py`（已完成，误差 3e-16） |
| 60 章：12 变量力分配 QP，多求解器对比 | `qp.py` + `test_m1_qp.py`；求解器对比留到 M4（MPC 需要热启动） |
| 70 章：推导 SRBD 的 A,B | M2 主任务 |
| 90 章：手装站立 WBC QP | M3 主任务 |
| 110 章：OCS2 时域/迭代次数对精度影响 | 用自研 MPC 做同样实验（时域 N、QP 迭代上限、控制频率） |
| 190 章：Go2 trot 训练曲线 + reward 分项 | M5 主任务 |
| 240 章：HierarchicalWbc 逐行对照章节知识点 | M5 笔记任务 |
