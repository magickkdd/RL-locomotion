# 进度（Go2 MPC + FSM + RL 调权重）

| 项 | 状态 | 证据 | 说明 |
|---|---|---|---|
| **Min** | ✅ 通过 | `logs/min_0p5.csv`；`docs/media/min_trot.mp4` | 20 s @0.5 m/s：vx 0.427、z_min 0.247、tilt 2.6°、τ 6.5 N·m、未摔 |
| **Fsm** | ✅ 通过 | `logs/fsm_0p5.csv`；`docs/media/fsm_trot.mp4` | 同上（见下方说明），三项验收同时满足 |
| **Policy** | ⛔ 未完成 | — | 无 ckpt：本地无 Isaac Gym、云端无可用入口；推理入口已接好，缺权重 |
| **云端训练链路** | 📦 已备好，未实测 | `scripts/cloud/run.sh`、`RL_Environment/tasks/go2.py` | 无 `/data`、无云端 CLI，无法实测吞吐/曲线/ckpt |

## 验收（Phase 2，口径定死）

base z > 0.15 m、|roll|,|pitch| < 15°、平均速度误差 < 0.2 m/s，三项同时满足：

| 运行 | z_min | tilt max | vx_mean | \|v−0.5\| | 判定 |
|---|---|---|---|---|---|
| Fsm 20 s @0.5 | 0.247 | 2.6° | 0.427 | 0.073 | ✅ |
| Min 20 s @0.5 | 0.247 | 2.6° | 0.427 | 0.073 | ✅ |

控制耗时（本地 CPU，FSM 全链路含状态估计+腿+MPC）：mean **1.29 ms**，p99 **2.05 ms**（100 Hz 预算 10 ms）。
步态实测：足端抬升 4.8 cm，2 s 内 9–10 次（≈2.3 Hz trot），非滑行。

## Min 与 Fsm 数值相同的原因

`Parameters.bridge_MPC_to_RL=True`（本地桥必须用扁平数组接口）时，FSM 直接进入 `LOCOMOTION` 状态，
该状态调用的就是 `ConvexMPCLocomotion`，与 Min 完全同一控制器、同一组固定权重、同一 gait。
差异只出现在启动/恢复（RecoveryStand）与安全切换，稳态下不可区分——如实记录，不算消融有效。

## 地形能力边界（2026-12-02，只改地形，未调参）

| 地形 | 幅度 | 结果 |
|---|---|---|
| flat | — | 20 s 不摔，0.427 m/s（= 基线，Δv<0.001、Δtilt 0.1°） |
| rough | 2 / 5 / 10 cm | 20 s 均不摔，0.424 / 0.426 / 0.428 m/s，姿态 3.3 / 3.9 / 9.2° |
| stairs | 5 / 10 cm | **3.1 s / 3.2 s 翻倒**（正面撞立沿） |
| rough 5 cm（Min） | 5 cm | 与 Fsm 逐项一致（同一控制器） |

详见 [docs/terrain_boundary.md](docs/terrain_boundary.md)；视频 `docs/media/terrain_*.mp4`。

## 未完成项

- Policy 闭环（需要云端训练出的权重）。
- 云端吞吐标定、TensorBoard 曲线、ckpt 下载（无云端入口）。
- sim-to-real（明确不做）。
