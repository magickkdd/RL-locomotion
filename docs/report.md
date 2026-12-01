# 报告：Go2 MPC + FSM + RL 调权重（集成上游）

## 1. 架构

```
云端 A100 / Isaac Gym（训练）
  tasks/go2.py  ──obs(48)──► PPO(rsl_rl) ──► 12 维 MPC 权重
本地 MuJoCo（推理/录像，CPU）
  run_mujoco.py → RobotRunner{Fsm,Min,Policy}
     ├─ Policy: WeightPolicy(权重) → ConvexMPC → LegController
     └─ Fsm/Min: 固定权重 → ConvexMPC → LegController
  ConvexMPC(C++/OSQP, 50 Hz) 输出 4 足 GRF → 腿控制器算力矩 → MuJoCo(1 kHz)
```

配置单一来源：`configs/go2.yaml`（质量 15.206 kg、惯量、连杆、关节顺序、限幅、站姿）；
本地桥 `RL_Environment/mujoco_bridge.py` 与云端 `tasks/go2.py` 都从它读。

## 2. 各阶段实测（本地）

| 指标 | Fsm | Min |
|---|---|---|
| 指令 | 0.5 m/s × 20 s | 0.5 m/s × 20 s |
| 平均速度 | **0.427 m/s**（误差 0.073） | 0.427 m/s |
| base z 最小 | 0.247 m | 0.247 m |
| roll/pitch 峰值 | **2.6°** | 2.6° |
| τ 峰值 | 6.5 N·m | 6.5 N·m |
| 是否摔 | 否 | 否 |
| 控制耗时（全链路） | mean 1.29 ms / p99 2.05 ms | 同 |
| 步态 | 抬脚 4.8 cm，≈2.3 Hz trot | 同 |

## 3. 消融表

| 配置 | 速度误差 | 姿态峰值 | 摔倒 | 备注 |
|---|---|---|---|---|
| Min（固定权重） | 0.073 | 2.6° | 否 | 上游最小控制器 |
| Fsm（固定权重） | 0.073 | 2.6° | 否 | 稳态与 Min 同一控制器（见 PROGRESS 说明） |
| Policy（RL 动态权重） | — | — | — | **未执行**：无 ckpt（云端不可达） |

## 4. 限制与未完成

- **Policy 未闭环**：训练在云端 Isaac Gym，本机没有云端入口，未产生 ckpt。推理入口与权重加载路径已接好。
- **云端链路未实测**：`run.sh`/`go2.py` 已按规矩写好，但无 `/data` 与云端凭证，吞吐/曲线/ckpt 均无实测数据。
- **sim2real 未做**（明确不在此范围）。
- 本地只验证了平面地面 trot，未做地形/感知。
