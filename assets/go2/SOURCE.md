# Go2 资产来源（自动生成，勿手改）

生成时间：2026-11-30T22:07:04+08:00

## MJCF
- 仓库：https://github.com/google-deepmind/mujoco_menagerie
- 子目录：unitree_go2
- commit：`79a68d43c43bf2a2b281495be4c0fe7759506db2`
- 主文件：`mjcf/scene.xml`（含地面），本体：`mjcf/go2.xml`
- 执行器：12 个 `<motor>`（力矩控制，ctrlrange 见 xml）
- home 关键帧：qpos z=0.27, 腿部 [0, 0.9, -1.8]

## URDF
- 来源：robot-descriptions 3.4.0 → go2_description（unitree_ros）
- pinned commit：`267182b8521c8d6a631bab1fe63836873237a525`
- 主文件：`urdf/urdf/go2_description.urdf`（只取 urdf/config，未下 mesh；动力学不需要）
- 用途：Pinocchio 动力学（M1）；与 MJCF 的质量/惯量对照见 `docs/assets.md`
