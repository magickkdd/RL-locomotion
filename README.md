# RL_locomotion — Go2 分层运动控制（MPC + FSM + RL 调权重）

上游：[silvery107/rl-mpc-locomotion](https://github.com/silvery107/rl-mpc-locomotion)（Cheetah 风格凸 MPC + FSM + PPO 调 MPC 权重）。
本仓库把它适配到 **Unitree Go2**：本地用 MuJoCo 跑控制/推理/录像，云端用 Isaac Gym 训练权重策略。

```
                ┌───────────── 云端（A100，Isaac Gym）─────────────┐
                │  PPO：obs → 12 维 MPC 权重（动态调权）           │
                └───────────────────┬─────────────────────────────┘
                                    │ ckpt（.pth / TorchScript）
┌───────────────────────────────────▼──────────────────────────────┐
│ 本地（MuJoCo，CPU）                                                │
│   Policy ──weights──►  ConvexMPC(50 Hz) ──GRF──►  LegController    │
│                         ▲                          (PD/力矩)      │
│   FSM / Min ──固定 weights──┘                                     │
└──────────────────────────────────────────────────────────────────┘
```

## 三条命令复现

```bash
# 0) 环境（已有 $HOME/miniforge3 的 legged env 可直接用）
source $HOME/miniforge3/envs/legged/bin/activate

# 1) 编译 MPC python 绑定（C++/OSQP/qpOASES，-j2）
python -m pip install -e extern/rsl_rl
python -m pip install -e .            # 产出 mpc_osqp*.so

# 2) 本地跑控制器（MuJoCo，100 Hz 控制 / 1 kHz 仿真）
python scripts/run_mujoco.py --mode Fsm --vx 0.5 --duration 20
python scripts/run_mujoco.py --mode Min --vx 0.5 --duration 20
python scripts/run_mujoco.py --mode Policy --checkpoint checkpoints/Go2.pth --vx 0.5

# 录像（osmesa 离屏渲染）
python scripts/run_mujoco.py --mode Fsm --vx 0.5 --duration 10 --record docs/media/fsm_trot.mp4
```

## 两段式流程

| 阶段 | 位置 | 做什么 |
|---|---|---|
| 训练 | 云端 A100 + Isaac Gym | `scripts/cloud/run.sh` 一键：clone → 编译 → smoke → 长训 → 归档 ckpt/TensorBoard |
| 推理 | 本地 MuJoCo CPU | `--mode Policy --checkpoint <ckpt>`，纯 CPU，无需 GPU |

云端规矩（详见 `scripts/cloud/run.sh` 注释）：只上传单文件 `run.sh`；只有 `/data` 持久；
token 只从 `/data/secrets/gh_token` 读，不落盘、不进 URL；所有 writer 走 `$TENSORBOARD_LOGDIR`。

## 目录

```
MPC_Controller/      上游控制器：convex_MPC / FSM / 腿控制器 / 状态估计
RL_Environment/      上游 Isaac Gym 任务（新增 tasks/go2.py）+ 本地 MuJoCo 桥 mujoco_bridge.py
configs/go2.yaml     单一配置源（质量/惯量/连杆/关节顺序/限幅/站姿），本地与云端共用
assets/go2*/         Go2 资产：MJCF（本地仿真）+ URDF/meshes（Isaac Gym）
scripts/run_mujoco.py  本地三模式入口
scripts/cloud/run.sh   云端一键训练包
legacy/              自研 WBC/MPC（M0–M4，已停用，保留历史）
docs/                报告 / 日志 / 媒体 / 上游文档
```

## 状态

见 [PROGRESS.md](PROGRESS.md)：Min ✅ / Fsm ✅ / Policy ⛔（缺云端训练）/ 云端链路 📦（已备好，未实测）。

## 约定（踩过的坑，别重犯）

- 四元数：MuJoCo `qpos` 是 `(w,x,y,z)`，上游是 `(x,y,z,w)`。
- 关节：一律按名字映射（`actuator_trnid` / `jnt_qposadr`），禁止裸拷数组。
- 角速度：MuJoCo free joint 是本体系，上游要世界系 → `R @ ω_body`。
- 质量：以 MJCF 15.206 kg 为准（URDF 16.087 kg，差 0.881 kg）。
- 数值：numpy 2.x 下 `math.sin((1,1)数组)` 会报错，已在上游 LegController/orientation_tools 做标量化兼容。
