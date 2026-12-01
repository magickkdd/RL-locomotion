## 最终执行计划（含全部追加约束）

### 0. 命名与编号

- 仓库根 `/home/czx/RL_locomotion`，项目名/Python 包 = `rl_locomotion`；全文不出现 `legged-mini` 作为目录名。
- 单一编号：**M0 环境 / M1 动力学+QP / M2 简化模型 / M3 WBC / M4 MPC / M5 RL / M6 收官**；`qp.py`→M1，`cpp/`→M5。

### 1. 环境（M0）

`env/setup.sh`：
1. **首行自检**：`python3 -c "import venv"`。
   - 通过 → 主链：Miniforge（**TUNA → 官方**，装 `$HOME/miniforge3`，不改 `.bashrc`）→ env `legged`（py3.11）→ **pinocchio 优先 `conda-forge`** → 其余用 `python -m pip` 装 `mujoco qpsolvers osqp robot-descriptions onnx onnxruntime matplotlib pytest pyyaml`。
   - 不通过 → 回退链：**`get-pip.py --user` + `virtualenv`** + PyPI 轮子。
2. 主链单步 >20 min 未完成 → 该步失败，改走回退链。
3. **所有 pip 调用一律 `python -m pip`**（不用裸 `pip`）。
4. 自检：`import pinocchio, mujoco` + 打印版本、NQ/NV。

### 2. 资产

- MJCF：mujoco_menagerie 的 `unitree_go2`，**固定 commit**；URDF：robot-descriptions。两者版本/hash 写 `assets/go2/SOURCE.md`。
- 同机型质量/惯量差异逐连杆对比写入 `docs/assets.md`，不静默忽略。
- 建 `logs/` 并入 `.gitignore`。

### 3. Batch B 闸门（唯一判据）

`scripts/00_pd_stand.py`：`--duration` 走 CLI；`kp`/`kd`/`STAND_Q` 走环境变量；每步「读状态→τ=KP(q_d−q)−KD·qd→写执行器→mj_step」。

**通过 = 站立 5 s，且取 t≥1 s 的稳定段判定：roll/pitch <15°、四足接触力均 >1 N（稳定段内全程满足，不是单点采样）。**
不通过 → 停止并报告失败模式（执行器类型/力矩符号/坐标约定/接触参数），修「读状态→算力矩→写执行器→接触稳定」链路；**不写 wbc.py / mpc.py**。
30 s/10 s、CoM<2cm/5cm 属 M3，不用于闸门。

### 4. Batch C（M1）

`model.py`、`dynamics_scratch.py`（手写 RNEA）、`qp.py`（摩擦锥 + 12 变量力分配）、`tests/test_model.py`、`tests/test_qp.py`、`scripts/01_dynamics_check.py`。

验收：
- **FK 在非退化构型（关节角两两不同、非奇异）上比对，绝对误差 <1e-9 m，并同时报相对误差**；
- 手写 RNEA vs `pinocchio.rnea` 相对误差 <1e-8；
- RNEA ↔ ABA 互验；
- 力分配满足摩擦锥与合力约束。

### 5. Batch D（文档）

`README.md`、`PROGRESS.md`（M0–M6 + 两级验收线）、`docs/pathA_map.md`、`docs/notes/m1.md`、`docs/journal.md`、`docs/assets.md`。

### 6. 纪律

每轮只改一个变量、开关走环境变量；OCS2/IsaacLab 失败不阻塞；只写实际跑出的数值，RL 小规模验证必须标注。

### 7. 汇报（Batch B 结束先报，再动 M1）

① 环境是否干净（实际用了哪条链、是否回退）；② PD 站立结果 + 失败模式；③ M1 验收数值；④ 第 2 周需你手推/手写的部分。