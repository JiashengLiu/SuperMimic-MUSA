# 用 HybridRobotics 原生 G1 任务评测适配版策略

本仓库的 e24 源自 NJU 的 G1 真机复现项目。下面的命令将这类权重接入论文作者 HybridRobotics 发布的 `SuperMimic-GenCoord-G1`。策略沿用自己的 930 维历史观测、680 维动作目标和动作尺度，作者环境负责物理、奖励与终止。程序按名称映射全部 29 个关节，并校验 PD 增益、力矩上限和动作映射。[e24 来源](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/releases/tag/v1.1) · [作者仓库](https://github.com/HybridRobotics/supermimic)

先准备本仓库的 e24 发布资产，再在另一个目录创建作者仓库所需的 Python 3.13 环境。两个项目都使用 Python 包名 `supermimic`，导出与运行时分别指定自己的包路径。

```bash
export PORT=/absolute/path/to/SuperMimic-MUSA
export ASSETS="$PORT"
export MODEL=/absolute/path/to/your/checkpoint.pt
export OUT=/absolute/path/to/new-eval-directory
mkdir -p "$OUT"
cd "$OUT"
git clone https://github.com/HybridRobotics/supermimic.git
git clone https://github.com/HybridRobotics/mjlab_research.git
git -C supermimic checkout --detach 5fb92297ab4fe3d86629d9f0c635334791bb0d5f
git -C mjlab_research checkout --detach 379c55e88b1dec73f93943e524a879b2ebbf45c5
cd supermimic
uv sync --frozen --python 3.13
export AUTHOR_PYTHON="$PWD/.venv/bin/python" OMP_NUM_THREADS=1 MUJOCO_GL=disable
PYTHONPATH="$PORT/src" "$AUTHOR_PYTHON" "$PORT/scripts/musa/export_actor_for_eval.py" \
  "$ASSETS/deploy_artifacts/ckpts/e24_0355000.pt" "$OUT/e24.jit"
PYTHONPATH="$PORT/src" "$AUTHOR_PYTHON" "$PORT/scripts/musa/export_actor_for_eval.py" \
  "$MODEL" "$OUT/candidate.jit"
env -u PYTHONPATH "$AUTHOR_PYTHON" "$PORT/scripts/musa/evaluate_hybridrobotics.py" \
  --assets "$ASSETS" --out "$OUT/results.json" --trajectory-dir "$OUT/trajectories" \
  --policy e24 "$OUT/e24.jit" --policy candidate "$OUT/candidate.jit"
```

从首帧开始，足底摩擦为 1，无观测噪声和域随机化。CPU Warp 以 200 Hz 推进，策略以 50 Hz 控制。记录实际完成的步数，原任务返回的终止项，以及全片归一化回报。归一化使用整段理论最大回报，提前终止后的剩余帧贡献零。视频可使用输出的逐策略轨迹，每条轨迹止于它实际的终止帧。[论文附录 F](https://arxiv.org/pdf/2610.28480)

本命令验证的是单段闪身步。论文的主评测覆盖 129,514 段 BONES-SEED 训练动作。作者仓库的 `scripts/benchmark.py` 另外测量仿真和世界模型的吞吐率。计算 NJU G2 速度中止次数时，使用本仓库独立的 [MUSA G2 测试](MUSA.md)。

## 单卡续训后的实测对照

从 NJU v1.1 发布的第 355000 步 e24 出发，在一张 MTT S4000 上分别按简化配置和 e24 继承配置训练。两次均固定取第 96 次策略更新后的权重。下表前两列结果由作者环境在 CPU 上运行策略与物理得到，后两列由 Unitree G2 场景在 CPU 上仿真、S4000 上运行策略得到。三份策略使用同一段 21.92 秒的闪身步。

| 权重 | 作者 G1 完成步数（共 1096 步） | 作者 G1 全片归一化回报 ↑ | G2 关节 RMSE（rad）↓ | G2 速度中止触发步数 |
|---|---:|---:|---:|---:|
| NJU 发布的 e24 | 1096 | 0.756166 | 0.243374 | 0 |
| S4000 简化配置续训 96 次 | 724 | 0.306384 | 0.38827 | 1 |
| S4000 继承 e24 配置续训 96 次 | 1096 | 0.752390 | 0.246410 | 0 |

简化配置在作者环境的 14.48 秒触发骨盆高度终止，当时高度较参考低 0.252 m。继承配置与 e24 都运行到动作结束。三份策略在 G2 均跑完全段、零跌倒。继承配置满足本适配项目预先采用的 G2 判据，即完成全段、零跌倒、零速度中止，关节 RMSE 不超过同场景 e24 的 110%（0.26771 rad）。

两次续训的策略更新次数相同。简化训练采样 16,384 条环境转移，继承配置采样 1,142,784 条，且恢复了原奖励、重置、域随机化、优化器状态与训练批量。这组比较支持按 e24 配置续训保留本动作的跟踪能力。单项设置的贡献和多动作泛化需要另外测量。[继承配置及训练命令](MUSA.md)

[三栏对照视频](musa/g1-comparison.mp4) · [作者环境原始分数](musa/g1-comparison.json)。视频依次展示原始动作片段、NJU复现的 G1 重定向参考、S4000 对齐配置的闭环回放。原片来自 NJU 发布演示左栏，对齐偏移为 149 个控制帧（2.98 秒）。控制频率为 50 Hz，视频帧率为 25 fps。[视频来源](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/releases/tag/v1.1) · [参考轨迹的帧偏移](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/blob/v1.1/docs/REAL_ROBOT_LEAN35KFS.md#how-the-clip-was-made)

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the [BONES Motion Capture Dataset License Agreement](https://bones.studio/info/seed-license).
