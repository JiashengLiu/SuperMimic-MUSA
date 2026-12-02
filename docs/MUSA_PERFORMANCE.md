# SuperMimic e24 在 MTT S4000 与 RTX 4090 D 上的单卡速度

用 NJU v1.1 发布的闪身步策略 `e24_0355000.pt` 续训，单张 S4000 在 4096 个 G1 环境中达到 **1,077 个环境转移/秒**，折合每次策略更新 **9.51 秒**（含采样）。两端各用 8 个 CPU MuJoCo 环境提供回放时，单次学习更新在 S4000 上用 **7.228 秒**，在 RTX 4090 D 上用 **2.170 秒**，后者的更新吞吐为前者的 **3.33 倍**。同一策略在 4096 批量下，RTX 4090 D 的前向吞吐为 S4000 的 **3.10 倍**。单样本推理耗时分别为 **0.200 ms** 和 **0.574 ms**。两台设备均为单卡，测量日期为 2026-12-02。[S4000 训练](musa/perf-s4000-training.json) · [S4000 前向](musa/perf-s4000-inference.json) · [RTX 4090 D 前向](musa/perf-rtx4090d-inference.json)

## S4000 在 4096 个并行环境下的训练吞吐

一个环境转移指一个 G1 推进一个 20 ms 控制步，内含四个 5 ms 物理子步。Warp-MUSA 推进物理，PyTorch MUSA 运行策略、世界模型和价值网络。训练沿用 e24 的优化器状态、奖励、域随机化与重置设置。世界模型每次更新取 10 批，每批 2048 个八步窗口。策略批量为 4096，想象时域为 32 步。[e24 训练配置](MUSA.md)

| 计时区间（从前一更新完成到后一更新完成） | 环境转移 | 学习更新 | 采样与循环开销（秒） | 学习（秒） | 合计（秒） | 全流程环境转移/秒 |
|---|---:|---:|---:|---:|---:|---:|
| 第 42 步后至第 47 步后 | 20,480 | 2 | 3.779 | 14.988 | 18.767 | 1,091 |
| 第 47 步后至第 52 步后 | 20,480 | 2 | 3.957 | 15.066 | 19.022 | 1,077 |
| 第 52 步后至第 57 步后 | 20,480 | 2 | 3.829 | 15.325 | 19.153 | 1,069 |

训练入口运行 57 个并行控制步，共执行 7 次学习更新。第 42 步完成首个更新后开始计时。表中三个连续窗口来自同一次训练。每次世界模型更新开始前、策略和价值网络更新结束后均同步显卡。用窗口总时间扣除学习时间，可得 **5,349 个环境转移/秒** 的采样吞吐中位数，其中包括策略前向、物理、奖励、重置、回放写入和循环开销。三个窗口均在末次检查点写盘前结束。[原始分段耗时](musa/perf-s4000-training.json)

在仓库根目录准备好 e24 资产和 Warp-MUSA 环境后运行以下命令。输出目录需使用新名称，脚本会写入训练检查点和 `training-throughput.json`。这个基准调用本仓库的 S4000 训练入口。[环境与资产准备](MUSA.md) · [训练计时脚本](../scripts/musa/benchmark_e24_training.py)

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1
export PATH="/usr/local/musa/bin:$PATH"
.venv-warp-musa/bin/python scripts/musa/benchmark_e24_training.py \
    --output logs/benchmark-e24-training
```

## 策略和动力学网络的前向速度

策略从 930 维历史观测和 680 维目标产生 29 维动作。世界模型动力学 MLP 从 71 维状态特征、29 维动作和 33 维仿真参数产生 70 维状态增量。以下是显卡驻留张量的一次同步前向。倍率用同一行的 RTX 4090 D 吞吐除以 S4000 吞吐，按未舍入值计算。

| 网络 | 批量 | S4000（ms/批） | RTX 4090 D（ms/批） | S4000（样本/秒） | RTX 4090 D（样本/秒） | 4090 D / S4000 吞吐 |
|---|---:|---:|---:|---:|---:|---:|
| 策略 | 1 | 0.574 | 0.200 | 1,743 | 5,001 | 2.87× |
| 策略 | 256 | 2.185 | 0.313 | 117,138 | 819,096 | 6.99× |
| 策略 | 4096 | 7.163 | 2.313 | 571,860 | 1,770,939 | 3.10× |
| 动力学 MLP | 1 | 0.389 | 0.090 | 2,567 | 11,157 | 4.35× |
| 动力学 MLP | 256 | 1.322 | 0.206 | 193,650 | 1,245,028 | 6.43× |
| 动力学 MLP | 4096 | 5.773 | 1.960 | 709,548 | 2,089,744 | 2.95× |

| 设备 | 驱动 | PyTorch 与后端 | Python / NumPy |
|---|---|---|---|
| MTT S4000 48 GiB | `5.2.0-server` | PyTorch `2.11.0.post1`，torch_musa `2.11.0.post1+b431668` | 3.10.12 / 1.25.0 |
| GeForce RTX 4090 D 24 GiB | `570.211.01` | PyTorch `2.7.1+cu118`，CUDA Runtime 11.8 | 3.13.5 / 2.1.3 |

两端均采用 PyTorch eager、FP32、关闭 TF32，策略和动力学网络使用同一 e24 检查点。脚本按 NumPy PCG64 种子 42 生成输入，六组输入、检查点及计时脚本的 SHA-256 在两台机器上逐项一致。每组先预热 10 次并同步，再测 5 轮，每轮 30 次，每次前向完成后同步。表中取五轮耗时的中位数，已排除权重加载、生成输入和主机到显卡的传输。每个批次的前 8 条输出（批量 1 时取 1 条）均通过对应设备的 CPU FP32 对照（`atol=rtol=1e-4`）。[S4000 原始五轮](musa/perf-s4000-inference.json) · [4090 D 原始五轮](musa/perf-rtx4090d-inference.json) · [前向基准](../scripts/musa/benchmark_e24.py)

从仓库根目录选择对应设备的命令。CUDA 命令面向此次使用的 Python 3.13 环境，为旧检查点里的 `pathlib.PosixPath` 注册其序列化名称。

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1
checkpoint=deploy_artifacts/ckpts/e24_0355000.pt

# MUSA
.venv-musa/bin/python scripts/musa/benchmark_e24.py \
    --device musa:0 --checkpoint "$checkpoint" --output s4000-e24-inference.json

# CUDA（已激活 CUDA PyTorch 环境）
python - scripts/musa/benchmark_e24.py --device cuda:0 \
    --checkpoint "$checkpoint" --output cuda-e24-inference.json <<'PYTHON'
from pathlib import PosixPath
import runpy, sys, torch
torch.serialization.add_safe_globals([(PosixPath, "pathlib.PosixPath")])
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
PYTHON
```

## 相同 e24 配方的学习更新速度

两台机器各用 8 个原生 CPU MuJoCo 3.5.0 环境，从同一段闪身步采集回放。显卡按 e24 的原始批量更新模型，世界模型使用 10 批、每批 2048 个八步窗口，策略使用批量 4096、想象时域 32 步，价值网络使用 5 轮、每轮 4 个小批。两端均恢复原有优化器状态，以 eager FP32 运行、关闭 TF32，学习器计时脚本和起始权重的 SHA-256 一致。两端分别采集与抽样，实际回放样本可能不同。

| 单次学习更新中的阶段 | S4000（秒） | RTX 4090 D（秒） | 4090 D / S4000 更新吞吐 |
|---|---:|---:|---:|
| 世界模型 | 1.749 | 0.545 | 3.21× |
| 策略与价值网络 | 5.479 | 1.623 | 3.38× |
| 两阶段合计 | 7.228 | 2.170 | 3.33× |

每次开始和完成一个学习阶段时同步显卡。52 个控制步内共完成 5 次更新，第 42 步的首次更新用于预热，表中各列取第 44、47、49、52 步四次更新的中位数。合计先逐次相加再取中位数。四次合计耗时在 S4000 上为 7.214、7.320、7.179、7.242 秒，在 RTX 4090 D 上为 2.228、2.173、2.159、2.166 秒。此项计时只含世界模型、策略和价值网络的学习更新，CPU 物理采样在计时区间之外。[S4000 原始记录](musa/perf-s4000-learner.json) · [4090 D 原始记录](musa/perf-rtx4090d-learner.json) · [学习器基准](../scripts/musa/benchmark_e24_learner.py)

从仓库根目录运行对应设备的命令。两端均需原生 MuJoCo 3.5.0 和已准备好的 e24 资产，分别使用新的输出目录。

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1
fail_resets=motions/shanshen_duosuomao/reset_points_lean35kfs.csv

# MUSA（此环境含 MuJoCo 3.5.0）
.venv-warp-musa/bin/python scripts/musa/benchmark_e24_learner.py \
    --device musa:0 --assets . --fail-reset-list "$fail_resets" \
    --output logs/benchmark-e24-learner-s4000

# CUDA（已激活 CUDA PyTorch 环境）
python scripts/musa/benchmark_e24_learner.py \
    --device cuda:0 --assets . --fail-reset-list "$fail_resets" \
    --output logs/benchmark-e24-learner-rtx4090d
```

## 已有的 NVIDIA 参考结果

NJU v1.1 报告，单张 RTX 5090 在 4096 个环境下的仿真吞吐约为 **20 万个环境步/秒**。其仿真基准使用随机动作推进环境。本页 S4000 的 5,349 个转移/秒还计入策略前向和写回放，1,077 个转移/秒还计入学习更新。这三项的计时范围不同。上文的跨卡倍率来自同一项实测基准。[NJU 吞吐结果](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/blob/v1.1/docs/METHOD.md#results) · [NJU 仿真计时脚本](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/blob/v1.1/scripts/bench_sim_speed.py)
