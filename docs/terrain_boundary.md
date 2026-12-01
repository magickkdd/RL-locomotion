# 地形能力边界（Fsm / Min，固定参数，只改地形）

**协议**：同一控制器与参数（`MPC_Controller/Parameters.py` 未改）、同一初始站姿、速度指令 0.5 m/s、每次 20 s；
地形之外只动 `TERRAIN / TERRAIN_AMP / TERRAIN_SEED`。地形非平地时出生点抬高（足迹最高点 + 2 cm），落地稳定 1 s 后开始计时与计分。
摔倒判据：`base z < 0.15 m` 或 `|roll| > 60°` 或 `|pitch| > 60°`（任一即判摔，记录首次满足时刻）。

| 编号 | 地形 | 幅度 | 模式 | 摔倒时间 [s] | 平均前进速度 [m/s] | 姿态峰值 [deg] | 水平距离 [m] | 四足接触率 | 足端最大离地 [m] | τ 峰值* [N·m] |
|---|---|---|---|---|---|---|---|---|---|---|
| T0 | flat | — | Fsm | 20.0（未摔） | 0.427 | 2.7 | 8.54 | 30% | 0.034 | 50.5 |
| T1 | rough | 2 cm | Fsm | 20.0（未摔） | 0.424 | 3.3 | 8.49 | 30% | 0.052 | 34.5 |
| T2 | rough | 5 cm | Fsm | 20.0（未摔） | 0.426 | 3.9 | 8.51 | 29% | 0.077 | 39.2 |
| T3 | rough | 10 cm | Fsm | 20.0（未摔） | 0.428 | 9.2 | 8.56 | 28% | 0.120 | 62.7 |
| T4 | stairs | 5 cm | Fsm | **3.1** | 0.025 | 180.0 | 0.51 | 2% | 0.566 | 583.7 |
| T5 | stairs | 10 cm | Fsm | **3.2** | 0.019 | 92.4 | 0.38 | 3% | 0.309 | 127.0 |
| T6 | rough | 5 cm | **Min** | 20.0（未摔） | 0.426 | 3.9 | 8.51 | 29% | 0.077 | 39.2 |

\* τ 峰值是控制器**原始指令**（应用前已按 MJCF ctrlrange 截幅）。逐项核对过峰值时刻：
T0 的 50.5 来自启动 0.11 s（t>1 s 后峰值 31.7）；T3 的 62.7 出现在 **8.6 s**（踩到土包的冲击帧，非启动）；
T4/T5 的 583.7 / 127.0 出现在 **翻倒之后**（3.1 / 3.2 s 已判摔，之后是控制器乱蹬）。

## 结论

**Fsm 在起伏地形上到 10 cm 仍能稳定行走（20 s 不摔、速度 0.428 m/s、姿态峰值 9.2°）；台阶 5 cm 就上不去——
以 0.5 m/s 正面撞上 5 cm 立沿会在约 3.1 s 翻倒。** 也就是说：
- 连续起伏（可踩、可跨）能力：≥10 cm（本轮未触顶，T3 未摔）；
- 离散台阶（需要抬腿跨越）：**< 5 cm**（5 cm 已必摔）。

Min 与 Fsm 在 rough 5 cm 上逐项一致（同一控制器、同一权重，见 PROGRESS 说明），本次未体现 FSM 的增益。

## 复现

```bash
python scripts/terrain_sweep.py          # 7 档，写 logs/terrain_boundary_summary.csv 与 docs/media/terrain_*.mp4
python scripts/run_mujoco.py --mode Fsm --terrain rough --amp 0.10 --seed 7 --duration 20 --shadows \
       --cam-elev -15 --cam-dist 2.6 --record docs/media/terrain_rough10.mp4
```

地形实现：`RL_Environment/mujoco_bridge.py`（`TERRAIN=flat|rough|stairs`、`TERRAIN_AMP`、`TERRAIN_SEED`）。
rough 为 201×201、8×8 m 高度场，固定 seed 高斯低通后归一化，相邻格高差 ≤2 cm；stairs 为 3 级 box，每级高 `AMP`、宽 0.4 m。
