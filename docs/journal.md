# 实验日志

只记录**实际跑出来**的数字与失败模式。每条包含：命令、输入、结果、结论。
格式固定，便于 M6 写报告时直接引用。

---

## 2026-11-30 · M0 环境

**命令** `bash env/setup.sh`

- 首行自检 `python3 -c "import venv"` 通过 → 走主链。
- Miniforge：TUNA 6.4 MB/s 成功（GitHub 官方源 30 s 超时，符合预期）。
- conda env `legged`：`mamba create -c TUNA/conda-forge -c conda-forge python=3.11 pinocchio`，8 min 27 s，exit=0。
- pip：`python -m pip install mujoco qpsolvers osqp robot-descriptions onnx onnxruntime matplotlib pytest pyyaml`，39 s。
- 自检：`python 3.11.18 / numpy 2.4.6 / pinocchio 4.1.0 / mujoco 4.0.1` → **RESULT=main，未触发回退链**。

**结论**：主链可用；后续若换机器，先看 TUNA 是否需要镜像替换。

---

## 2026-11-30 · M0 资产（三次才成功，记下路径）

1. `git clone --sparse` mujoco_menagerie：`Clone succeeded, but checkout failed`，随后 sparse-checkout 卡死（GitHub 限速）。
2. 逐文件 `raw.githubusercontent.com`：18 个文件 400 s 未下完（单个 mesh 2.86 MB，≈20 KB/s）。
3. **改成「`--no-checkout` 取文件清单 + jsDelivr CDN 逐文件下载」**：18 个文件几秒完成（实测 920 KB/s，是 raw 的 45 倍）。
   验证：MJCF 加载 `nq=19 nv=18 nu=12 nbody=14 mass=15.206 kg`。

URDF 一侧同样是坑：`robot_descriptions.load_robot_description()` 会整仓 checkout `unitree_ros`（726 个文件），实测 1.3 文件/s。改为**预置它的缓存目录**：

```bash
git init ~/.cache/robot_descriptions/unitree_ros
git -C ... remote add origin https://github.com/unitreerobotics/unitree_ros.git
git -C ... fetch --depth 1 --filter=blob:none origin 267182b...   # robot-descriptions 的 pinned commit
git -C ... sparse-checkout set robots/go2_description/urdf robots/go2_description/config
git -C ... checkout FETCH_HEAD
```

之后 `from robot_descriptions.go2_description import PACKAGE_PATH` 直接复用，来源与版本仍由 robot-descriptions 决定。

---

## 2026-11-30 · M0 冒烟

**命令** 内联脚本：`mj_resetDataKeyframe(home)` + 1000 步零力矩

- 1000 步 0.324 s → 2.00 s 仿真（≈6k steps/s）。
- `qpos` 有限，z 从 0.27 塌到 0.077 m（零力矩下正常），ncon=7。
- 结果：SMOKE_OK。

---

## 2026-11-30 · M0 闸门（PD 站立）

**命令** `python scripts/00_pd_stand.py --duration 5`（kp=20, kd=1.0）

| 指标 | 值 | 判定 |
|---|---|---|
| 仿真时长 | 5.000 s | 达标 |
| 稳定段 max\|roll,pitch\| | 5.54° | < 15° |
| 四足最小法向力 | 25.89 N（FR/FL 25.89，RR/RL 42.61） | > 1 N |
| 机身高度 | 0.195 m | > 0.15 m |

→ **RESULT=PASS**（按闸门判据）。

但诊断发现：**四足法向力合计 137 N < 体重 149.2 N**。逐接触检查：

```
floor vs FL 26.20 N | floor vs FR 26.20 N
floor vs ?   6.18 N | floor vs RL 42.21 N
floor vs ?   6.17 N | floor vs RR 42.21 N
sum = 149.17 N = weight
```

两条 6.18 N 的接触是**小腿碰撞体蹭地**；膝关节静差 15–25°，机器人实际是「蹲着用小腿撑着」。

**单变量修正**：kp 20→45（kd 不变）

| 指标 | kp=20 | kp=45 |
|---|---|---|
| 稳定段 tilt | 5.54° | **1.26°** |
| 四足最小力 | 25.89 N | **31.39 N** |
| 机身高度 | 0.195 m | **0.247 m** |
| 接触数 | 6（4 足 + 2 小腿） | **4（只有足）** |
| 合力 | 137 N | **149.18 N = 体重** |
| 膝静差 | 15–25° | 7.4–9.8° |

**结论**：kp=45/kd=1 作为 M3 力矩内环基线；kp=20 的失败模式（小腿接地、力分配失真）留作负例。

---

## 2026-11-30 · 一个自己造的坑：执行器顺序

用内联脚本复算 kp=45 的稳态时，我写了 `data.ctrl[:] = tau`（tau 按 qpos 关节顺序 FR,FL,RR,RL 排列），得到 z=0.058 m、关节角翻转 180°、合力 167 N 的荒谬结果。

原因：MuJoCo 的 `ctrl` 顺序是 **XML 执行器声明顺序**（FL,FR,RL,RR），`qpos` 是**运动树顺序**；两者对本模型恰好错位。

**教训**：任何 `ctrl` 写入都必须经 `actuator_trnid` 建映射（`00_pd_stand.py` 一直是这么做的，所以它是对的）。对称的目标姿态会让这种接线错误在低增益下「看起来正常」，所以 M1 的随机测试构型必须是**非对称**的。

---

## 2026-11-30 · M1 动力学（5 个非退化随机构型）

**命令** `python -m pytest -q` → **19 passed**；`python scripts/01_dynamics_check.py`

| 指标 | 实测 | 阈值 |
|---|---|---|
| FK 绝对误差 | 3.003e-16 m | < 1e-9 |
| FK 相对误差 | 1.028e-16 | < 1e-9 |
| 手写 RNEA 相对误差 | 3.034e-16 | < 1e-8 |
| 质量矩阵（RNEA 列 vs CRBA） | 1.809e-15 | < 1e-8 |
| ABA↔RNEA 往返 | 8.704e-14 rad/s² | < 1e-9 |
| 力分配残差（相对） | 2.498e-07 | ≤ 1e-6 |
| 摩擦锥违反 | 0 | ≤ 1e-6 |

力分配 QP（12 变量 + 20 约束，OSQP eps=1e-9）：**1.24 ms**，四足各 39.5 N。

### 过程中真实的失败

1. `pin.Force.cross(v, f)` 在 Pinocchio 4.1 不存在（只有实例方法 `v.cross(f)`）→ 测试报 AttributeError。
2. 我最初的「非退化」判据（12 个关节角两两差 > 5°）过严，随机构型直接报错。改成：四腿之间要有差异 + 膝不伸直 + 足端雅可比最小奇异值 > 1e-3。
3. FK 解析期望算错：home 是折腿姿态，足端下沉 `2×0.213×cos(0.9)=0.2648 m`，我一开始写成 `2×0.213`，差 0.16 m。
4. OSQP 默认 `eps_abs=1e-3` 留下 1.0e-2 N 残差；把精度设到 1e-9 并改稀疏矩阵后降到 4e-5 N（相对 2.5e-7）。断言改为相对判据。

**结论**：M1 的「算法实现」与 Pinocchio 在数值上等价到机器精度。注意这只说明**递推实现**正确；URDF 解析的正确性由 FK 与解析链长对照、以及 `docs/assets.md` 的质量核对共同兜底。

---

## 2026-11-30 · M2 前置：MuJoCo 约定校准

用最小模型（单个自由体，重力/接触关闭）确认三件事：

- `qvel[3:6]` 是**本体系**角速度（先绕 z 转 90° 再给局部 x 角速度，得到的四元数 = Rz(90°)·Rx(0.2)）。
- `xfrc_applied` 的**力作用在该 body 的质心**、世界系；力矩是世界系纯力矩（力过质心不产生角速度，已验证）。
- `mj_forward` 之前 `xmat`/`xipos`/`cvel` 全为零 —— 见下一条。

## 2026-11-30 · M2 里真实踩的四个坑

1. **未 forward 就读状态**：`run_truth` 在 `mj_forward` 之前取 `base_rot()`，得到全零旋转矩阵 → `R_home` 是零矩阵、`p_true[0]=(0,0,0)`，于是"真值位移 23.4 cm、姿态 0.00°"这种自相矛盾的结果。修：`Sim.__init__` 里 reset 后立刻 `mj_forward`。
2. **ZOH 跑快 10 倍**：50 Hz 离散模型在 2 ms 循环里每步都乘一次 20 ms 的 `Ad`，有效增长率 125 1/s，状态 0.2 s 冲到 3.6e6。修：状态只在 20 ms 网格推进，中间采样保持。
3. **初始速度取错时刻**：`x0` 的 v/ω 是在扰动循环**之后**取的，`x0` 里混进了末时刻速度（-0.038 m/s），把 1.66° 的误差放大成 5.92°。
4. **线性化点失配**：参数在 home 求、状态在 settled 起步 → 足端力臂差 3.5 cm、CoM 差 2 cm，实测 λ 在模型里产生恒定力矩，被不稳定模态放大到 72°。修：`srbd_params_from_mjcf(xml, qpos)` 支持在任意构型重建参数，settled 口径改为在该构型重新线性化（72° → 12°）。

## 2026-11-30 · M2 结果与归因

A/B 解析 vs 中心差分（1e-6）：A 绝对 9.7e-10、B 2.7e-9；有量纲项相对 1.2e-11 / 4.8e-9。

0.5 s 开环（home 起点、实测 λ 作输入、pd kp=45/kd=1）：

| 模型 | pos RMSE | att RMSE |
|---|---|---|
| 非线性 RK4 2 ms | 1.55 mm | 1.66° |
| 连续线性 A/B RK4 2 ms | 1.55 mm | 1.94° |
| 离散 Ad/Bd 2 ms | 1.55 mm | 1.94°（与连续逐位一致） |
| 离散 Ad/Bd 50 Hz | 20.2 mm | **16.62°** |
| 非线性 + URDF 质量 | 30.8 mm | 1.76° |

- **50 Hz 姿态不达标的 14.7° 来自采样率**：同一实现 2 ms 只有 1.94°。A 的实部最大特征值 12.51 1/s（τ=80 ms），20 ms ZOH ≈ 10 ms 延迟，开环误差按 e^{12.5·0.5}≈500 放大。不是离散化写错（2 ms 与连续差 0.00 mm / 0.00°）。
- **模型偏差 1.9°**：真值里接触力矩峰值 −3.6 N·m 由关节力矩平衡掉，腿的合规运动吸收了扰动，SRBD 把这份力矩全算到刚体姿态上。
- **0.881 kg 质量账面**：理论垂直漂移 6.71 cm（½·g·Δm/m·T²），实测 RMSE 3.08 cm —— PD 腿把一部分偏差吸收了，所以不能直接拿理论值当预测。
- 稳态起点（重新线性化）：位置 0.06 cm、姿态 12.1°，偏差几乎全部来自腿的合规运动。

**纪律结论**：主口径 50 Hz 姿态未达标且可归因，不追加实验轮次，记「未达标」，M4 的 MPC 设计需 200 Hz 预测步长或显式延迟补偿（或在闭环保留反馈）。

---

## 2026-11-30 · M3 WBC 闭环站立

### 先校准的三个约定

1. `qpos` 四元数：MuJoCo 是 `(w,x,y,z)`，Pinocchio 是 `(x,y,z,w)`。
2. free joint 速度：MuJoCo 线速度在世界系、角速度本体系；Pinocchio 两者本体系（用「绕 z 转 90° 后给局部 +x 速度」的最小实验验证）。
3. `xfrc_applied`：力作用在 body 质心、世界系；力矩是世界系纯力矩。

### 踩的坑（按代价排序）

1. **四元数顺序写反**：`run()` 把 Pinocchio 顺序的 q 直接写回 MuJoCo 做复位，机器人被转了 180°。
   症状极具误导性：Step1 站立直接翻（CoM 21.6 cm、tilt 33.9°、108 步 QP 不可行），PD 却正常（1.68 cm / 2.09°），
   看起来像「WBC 算法错」。修掉顺序后同一控制器一次达标。
   教训：跨库状态互换必须先写一对 `mj↔pin` 转换函数并单独验证，不要内联。
2. **qpsolvers 的 setup 开销**：每步重建 QP 均值 1.29 ms、最大 2.06 ms，不满足 p99<2 ms。改常驻 OSQP+热启动后 0.26/0.36 ms。
3. **重力项符号**：`h` 的重力在 Pinocchio 里是 `+m g (0,0,1)`；第一次修正写成 `-9.81`，得到 166.45 N（应为 149.17 N）。
4. **QP 变量维度**：把 `n` 写成 `3*nv + 2*nc`（78）而不是 `nv + 2*nc`（42），数组越界报 broadcast 错误。
5. `S` 的方向：`S(nv×nj)` 直接 `S @ τ`，不是 `S.T @ τ`。

### 模型一致性验证

- `h` 的重力项：**149.17 N**（MJCF 15.206 kg），不是 157.9 N。
- 静止时 QP 的 `Σλ_z = 149.17 N`，四足 31.1/31.1/42.3/42.3 N（与仿真实测 31.4/42.7 一致）。
- `M` 的关节对角比 `pin.crba` 大 0.01（armature），其余为 0。
- 阻尼 2.0 N·m·s/rad 作为广义力并入 `h`。

### 结果（站姿固定：PD 稳态 3 s 记录，CoM=(-0.0345,0,0.2269) m，base z=0.2472 m）

| 运行 | CoM max | tilt max | τ 峰值 | QP mean/p99/max | 不可行 | >2ms |
|---|---|---|---|---|---|---|
| Step1 WBC 30 s | 0.08 cm | 1.18° | 7.9 N·m | 0.264 / 0.355 / 1.017 ms | 0 | 0 |
| Step2 WBC + 20 N×0.15 s | 0.37 cm | 1.18° | 8.3 N·m | 0.269 / 0.393 / 0.889 ms | 0 | 0 |
| Step2 纯 PD 对照 | 0.56 cm | 2.10° | 8.5 N·m | — | — | — |

**结论**：主指标通过（CoM<2 cm、tilt<3°、τ 限内），WBC 在扰动下优于纯 PD（0.37 vs 0.56 cm，1.18° vs 2.10°），
QP p99 0.36 ms 满足 500 Hz。扰动幅度 3 N·s 只产生 0.37 cm 偏移，说明站姿刚度和摩擦锥约束都还有余量。

---

## 2026-11-30 · M4 trot 闭环（未通过，按停止条件停在 Step 1）

### 已修的真实缺陷（按代价排序）

1. **WBC 的力矩界写错块**：`lb[nv+nc:] = tau_min` 写到了 **λ 块**，等于把接触力限制在 τ 的 ±23.7/45.43 N，
   而 τ 反而无界。M3 四足站立时 λ≈37 N 恰好没撞上，所以没暴露；M4 双足支撑需要 λ≈75 N 时直接被卡在 45.4 N，
   机器人必然下沉。修正后 λ 可到 ~95 N，τ 正常限幅。
2. **MPC 力变量归一化后漏乘 `F_scale`**：把力按 mg/4 归一化后，动力学块写成 `-Bd` 而非 `-Bd*F_scale`，
   归一化力只有 1/37 的效力 → 模型等效自由落体（v_z 以 −g 增长）。这是在把 A 矩阵构建抽成 `_build_A()` 时引入的。
3. **接触雅可比没平移到球底**：WBC 的「不滑」约束加在足端 frame 原点，而真实接触点在球底（低 2.2 cm）。
   球形足可以绕真实接触点滚动，实测支撑足以 ~1 cm/s 向后漂，2 s 后 CoM 退 2 cm 并最终侧翻。
   平移到球底后 Step1 从「5 s 就摔」变成「4 s 内 z 稳定在 0.25」。
4. **Raibert 落足点漏算摆动期机身前移**：`p1 = hip + v·T_st/2` 少了 `v·T_sw`。1 m/s 时足端每周期落后
   0.18 m，足相对 CoM 累积到 −0.5 m（腿长 0.2 m）→ 拖地。修正为「落地时刻髋位置 + v·T_st/2 + 速度反馈」。
5. **速度指令突加**：1 m/s 指令直接进 PD 前馈（kd=20）等于 20 m/s² 的瞬时要，改成 1 s 斜坡。

### 仍然失败的模式

- **原地 trot 4.5 s 后滚转发散**：前 4 s（10 个周期）roll 在 ±1°，之后 1 s 内涨到 −27° 并摔。
  QP 全程 0 步不可行、MPC p99 4.5 ms（正常段），排除「接触力饱和/不可行」。
  倾向横向落足与支撑相横向力矩不足（对角线支撑时 roll 不可控，只能靠摆动相把足放到外侧），
  但没有最终归因，按规则不继续调。
- **1 m/s 时摆动足跟不上**：trot duty 0.55 下足端地速 = v/(1−duty) ≈ 2.2 m/s，
  五次多项式在 0.18 s 内走 0.4 m，加速度峰值 ~70 m/s²；w_swing 从 1→10→30 都不够
  （20 也不行），足相对 CoM 仍在 −0.5 m。说明需要关节空间 PD + IK，或把摆动任务做成硬约束/更高优先级。

### 数值

| 运行 | z_min | tilt | v_mean | MPC mean/p99 | WBC p99 | 不可行 |
|---|---|---|---|---|---|---|
| Step1 5 s | 0.253 | 7.5° | 0.04 | 3.0/4.5 ms | 0.55 ms | 0 |
| Step1 20 s | 0.079 | 31.1° | 0.01 | 3.9/11.2 ms | 1.26 ms | 0 |
| Step2 30 s | 0.078 | 51.8° | 0.01 | 55/475 ms | 1.30 ms | 0 |

（Step2 的 MPC 耗时是摔后状态病态导致，正常段 p99 ~6 ms。）

---

## 2026-12-01 · 架构迁移决策（M5 起）

**决策**：停用 M0–M4 的自研控制栈（`legacy/`），整体改为复用上游
`silvery107/rl-mpc-locomotion`：Cheetah 风格凸 MPC + FSM + PPO 调 MPC 权重。

**为什么**：
1. 自研路线在 M4 卡在 trot（原地 4.5 s 后滚转发散、1 m/s 摆动足跟不上）。继续调是在重写一个已经成熟的控制器，
   边际收益低；上游有完整的 FSM/步态/摆腿轨迹/接触序列与可训练接口。
2. 上游的 MPC 是 Python + C++ 绑定（OSQP/qpOASES），与本地 MuJoCo、云端 Isaac Gym 都能接。
3. 学习目标从「实现控制器」转为「集成 + 调优 + sim2real 前的基础设施」，这更接近岗位需求。

**保留**：`assets/go2/`（MJCF/URDF）、`env/setup.sh`、`src/rl_locomotion/model.py`（Pinocchio 封装），
以及两条已踩熟的约定：四元数 wxyz/xyzw、按名字映射关节与执行器。

## 2026-12-01 · Phase 0–2 踩坑

1. **Eigen 子模块拉不下来**：`.gitmodules` 指向 gitlab.com（本机 443 超时）。改用系统 Eigen 3.4
   （`/usr/include/eigen3`）软链到 `extern/eigen3`，编译通过；pybind11/qpOASES/rsl_rl 走 GitHub 正常。
2. **rsl_rl 版本**：默认 clone 到 6.0.0（API 不同），按上游 README 回退到 `2ad79cf`。
3. **numpy 2.x 兼容**：上游写于 numpy 1.x，`math.sin((1,1)数组)` 在 2.x 直接 TypeError。
   在 `LegController.computeLegJacobianAndPosition` 与 `orientation_tools.coordinateRotation/Quat.__init__`
   做标量化（`float(np.asarray(x).reshape(-1)[0])`），不动算法。
4. **关节名大小写**：配置模板 `{side}_hip_joint` 必须用大写 `FL/FR/...`，小写匹配不到 MJCF 关节。
5. **Min 与 Fsm 数值完全相同**：`bridge_MPC_to_RL=True` 时 FSM 直接进 LOCOMOTION，与 Min 是同一控制器；
   稳态不可区分，作为事实记录，不当作消融结论。
6. **云端不可达**：本机没有 `/data`、没有云端 CLI/凭证，Phase 4.2–4.3 的吞吐标定与训练无法执行；
   已交付 `scripts/cloud/run.sh` 与 `tasks/go2.py`，未编造任何吞吐/收益数字。

---

## 2026-12-02 · 地形能力边界测量（只改地形）

**实现**（`RL_Environment/mujoco_bridge.py`）：`TERRAIN=flat|rough|stairs`、`TERRAIN_AMP`、`TERRAIN_SEED`。
- rough：201×201 高度场覆盖 8×8 m，固定 seed 正态噪声 → `scipy.ndimage.gaussian_filter` 低通（sigma 从 3 格起，
  不满足梯度约束则 ×1.25，最多 30 轮）→ 归一化到 0..1，由 hfield 的 elevation 缩放到 `AMP`。
  实测相邻格高差 0.23 / 0.58 / 1.16 cm（2 / 5 / 10 cm 档），满足 ≤2 cm。
- stairs：3 级 box，每级高 `AMP`、宽 0.4 m，从 x=1.0 m 起。
- hfield 的 `size` 第 4 项（base）必须 **> 0**，写 0 会报 `size parameter is not positive`，用 1e-4。

**踩的坑（重要）**：出生高度最初按 (0,0) 点地形高度抬高，另外三只脚仍可能插进土包，
MuJoCo 给出 **648 kN** 的穿模接触力把机器人钉死 —— 表现为「20 s 原地不动但不摔」（vx=0.000、foot_z 恒定、τ 只有 2–5 N·m）。
改成「足底足迹内（±0.3 × ±0.22 m）最高点 + 2 cm」后恢复正常。**这类数值不会自己暴露成崩溃，只会伪装成"能力不足"。**

**结果**：rough 2/5/10 cm 均 20 s 不摔（0.424/0.426/0.428 m/s，姿态 3.3/3.9/9.2°；τ 峰值 62.7 N·m 出现在 10 cm 档 8.6 s 的土包冲击帧）；
stairs 5 cm 与 10 cm 分别 3.1 s / 3.2 s 翻倒；Min 与 Fsm 在 rough 5 cm 上完全一致。
接触力在踩到土包时可见 1–5 kN 的冲击尖峰（刚体+软接触的数值特性），控制器不使用接触力，不影响结论。

**seed** = 7（全表统一）。
