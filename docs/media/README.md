# 可视化惯例（每个里程碑都做）

## 命名与产出

| 文件 | 内容 |
|---|---|
| `<模块>_<动作>.gif` | 主展示（GIF，≤8 MB） |
| `<模块>_<动作>.png` | 首帧（当封面/汇报插图） |
| `<模块>_<动作>.mp4` | 可选：同内容高帧率版（体积约为 GIF 的 1/20） |

当前已产出：

| 模块 | 文件 | 内容 |
|---|---|---|
| M3 | `m3_stand.gif` / `.png` / `.mp4` | WBC 闭环站立 10 s，35° 斜视角 |
| M3 | `m3_collapse.gif` / `.mp4` | 零力矩 2 s 自然瘫倒（对照） |
| M4 | 待补 | trot 通过后录制 `m4_trot.gif` |

同步目录：`C:\Users\czx\Desktop\RL_media\`（WSL 下 `/mnt/c/Users/czx/Desktop/RL_media/`）。

## 渲染后端（按顺序试）

1. `MUJOCO_GL=osmesa`（conda-forge `mesalib`）—— 本机可用，默认。
2. `MUJOCO_GL=egl` —— 本机也可用（WSL GPU 直通）。
3. 兜底：Pinocchio FK + matplotlib 3D 骨架动画（丑但一定能出，需在汇报里注明「非 MuJoCo 渲染」）。

脚本：`scripts/05_media_m3.py`
```bash
python scripts/05_media_m3.py            # 640×480 @30fps，自动压到 ≤8 MB
```

## 体积策略

GIF 对写实渲染压缩率很差。脚本内按阶梯自动降级：
分辨率 1.0 → 0.8 → 0.75 → 0.6；帧率 30 → 15 → 10 → 7.5。
同时输出 MP4（30 fps 全分辨率），汇报时优先给 MP4。
