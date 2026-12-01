# RL_locomotion

按 LocoWiki《足式方向综合教学大纲》**路径 A**（~14 周、8 章）做的累积项目：
从零搭一个四足控制器，每完成一个模块，机器人的能力就多一层 —— 站立 → trot → 闭环 → RL 策略。

> 编号只有一套：**M0 环境 / M1 动力学+QP / M2 简化模型 / M3 WBC / M4 MPC / M5 RL / M6 收官**。
> 进度与验收证据见 [PROGRESS.md](PROGRESS.md)，大纲章节对照见 [docs/pathA_map.md](docs/pathA_map.md)。

## 当前状态

| 模块 | 内容 | 状态 | 证据 |
|---|---|---|---|
| M0 | 环境 + Go2 资产 + 力矩链路验证 | ✅ 完成 | `logs/setup.log`、`scripts/00_pd_stand.py` RESULT=PASS |
| M1 | Pinocchio 封装 / 手写 RNEA / QP 力分配 | ✅ 完成 | `pytest` 19 passed、`scripts/01_dynamics_check.py` PASS |
| M2 | SRBD + LIPM/DCM、线性化与 20 ms 离散化 | ✅ 模型通过 / ⚠️ 50 Hz 姿态未达标（可归因） | `pytest` 29 passed、`scripts/02_srbd_validate.py`、`logs/srbd_validation.csv` |
| M3 | WBC QP + 站立 30 s + 扰动恢复 | ✅ 完成 | `pytest` 38 passed、`scripts/03_stand_wbc.py`、`logs/stand_metrics.csv` |
| M4 | 凸 MPC + 步态 FSM + trot | ❌ 未通过（Step1 4.5 s 后滚转发散） | `pytest` 51 passed、`scripts/04_trot.py`、`logs/trot_metrics.csv` |
| M5 | RL 训练/导出/推理 + C++ 部署 | ⬜ 待开始 | — |
| M6 | 报告 / 演示 / 复盘 | ⬜ 待开始 | — |

## 快速开始

```bash
# 1) 环境（无需 sudo；Miniforge 装在 ~/miniforge3，不修改 .bashrc）
bash env/setup.sh
source ~/miniforge3/bin/activate legged

# 2) 资产（mujoco_menagerie 固定 commit 的 Go2 MJCF + unitree_ros 的 URDF）
PY=$(which python) bash env/setup_assets.sh

# 3) M0 闸门：PD 力矩控制站立 5 s
python scripts/00_pd_stand.py --duration 5          # 可用 KP/KD/STAND_Q 环境变量调参

# 4) M1 验收：手写动力学 vs Pinocchio
python -m pytest -q
python scripts/01_dynamics_check.py
python scripts/02_srbd_validate.py        # M2：0.5 s 开环 SRBD vs MuJoCo
python scripts/03_stand_wbc.py            # M3：WBC 站立 30 s + 扰动 vs 纯 PD
python scripts/04_trot.py                 # M4：trot（Step1 原地 / Step2 1 m/s）
```

`--duration` 走 CLI；`kp / kd / 目标关节角` 走环境变量 `KP / KD / STAND_Q`（每轮只改一个变量）。

## 可视化

每个里程碑都留 GIF（首帧 PNG + 可选 MP4），见 [docs/media/README.md](docs/media/README.md)：

| 模块 | 文件 |
|---|---|
| M3 站立 | `docs/media/m3_stand.gif`（10 s，35° 斜视角） |
| M3 瘫倒对照 | `docs/media/m3_collapse.gif`（零力矩 2 s） |

```bash
python scripts/05_media_m3.py     # 渲染后端 osmesa；自动压到 ≤8 MB
```
Windows 镜像：`C:\Users\czx\Desktop\RL_media\`

## 目录

```
env/                 环境与资产安装脚本（幂等，可重跑）
assets/go2/          MJCF（固定 commit）+ URDF；来源记录在 SOURCE.md
src/rl_locomotion/   spatial.py 空间代数 / dynamics_scratch.py 手写 RNEA
                     model.py Pinocchio 封装 / qp.py 摩擦锥+力分配
tests/               M1 数值验收（阈值来自计划）
scripts/             00_pd_stand.py（M0 闸门）、01_dynamics_check.py（M1 验收台）
docs/                pathA_map.md 章节映射、assets.md 资产差异、notes/ 笔记、journal.md 实验日志
logs/                运行产物（不入库）
```

## 这台机器的边界（已实测，不要在这里浪费时间）

- WSL2 / Ubuntu 22.04 / 8 核 / **7.8 GB 内存** / RTX 3050 **4 GB** → IsaacLab 不可行，M5 用 MuJoCo MJX 小规模训练。
- 无 PREEMPT_RT、无真机 → 实时性与硬件栈（路径 A 之外的 Part IV）只做概念验证，不做阻塞项。
- 到 GitHub 直连被限速（~20 KB/s）→ 资产走 jsDelivr CDN，conda 走 TUNA 镜像；脚本里都写了回退。
- OCS2 全量编译有 OOM 风险 → 不作为阻塞项，失败就转「源码精读 + 自研 MPC 对照」。

## 已记录的两个坑（都给过错误数字，值得记住）

1. **执行器顺序 ≠ 关节顺序**：MuJoCo 的 `ctrl` 按 XML 执行器顺序（FL,FR,RL,RR），`qpos` 按运动树顺序。直接 `data.ctrl[:] = tau` 会交叉接线；正确做法是用 `actuator_trnid` 建映射（见 `scripts/00_pd_stand.py`）。
2. **低 kp 会「蹲在小腿上」**：kp=20 时膝静差 15–25°，小腿碰撞体蹭地，四足法向力合计比体重少 8%；kp=45 才回到四足触地、合力=体重。

细节与数值见 [docs/journal.md](docs/journal.md)。
