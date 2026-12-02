# SuperMimic e24 在 MTT S4000 与 RTX 4090 D 上的单卡速度

单张 MTT S4000 和 RTX 4090 D 在相同的 e24 适配版训练循环中，分别实测到 **1,077** 和 **4,134 个环境转移/秒**。RTX 4090 D 的端到端训练吞吐是 S4000 的 **3.84 倍**。测量日期为 2026-12-02。两边使用同一 NJU e24 权重、同一闪身步、相同环境数、网络批量与学习更新次数。各自的驱动、物理后端、PyTorch 构建及宿主机不同，数值代表这两套实测系统。[S4000 原始训练计时](musa/perf-s4000-training.json) · [4090 D 原始训练计时](musa/perf-rtx4090d-adapter-training.json)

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

## 相同适配版训练循环的 RTX 4090 D 对照

两边均推进 4096 个 G1，以相同 e24 配方从第 355000 步权重额外执行 57 个并行控制步，真实更新 7 次。窗口从首个更新结束时开始，按 42→47、47→52、52→57 三段对齐，每段各有 20,480 个转移和 2 次学习更新。每张卡分别取这三个窗口的中位数。下表的更新耗时包含采样。

| 显卡 | 三段总耗时（秒） | 全流程转移/秒 | 采样阶段转移/秒 | 每次更新（秒） |
|---|---|---:|---:|---:|
| MTT S4000 | 18.767 / 19.022 / 19.153 | 1,077 | 5,349 | 9.511 |
| RTX 4090 D | 4.824 / 4.954 / 5.126 | 4,134 | 45,782 | 2.477 |

S4000 使用 PyTorch MUSA 2.11.0.post1、Warp-MUSA 1.12.0 和 MuJoCo Warp MUSA 3.6.0。RTX 4090 D 使用驱动 570.211.01、PyTorch 2.7.1+cu118、NVIDIA Warp 1.12.0 和 MuJoCo Warp 3.6.0。两边均使用 MuJoCo 3.5.0、PyTorch eager 训练和同一份适配版物理采样、奖励、重置及回放逻辑。测试补丁在独立副本中选择 CUDA 设备、Warp 执行流与 CUDA 同步计时。初始化、内核首次编译和写入末次检查点均在计时窗口之外。[用于 CUDA 测量的补丁](musa/e24-cuda-warp36.patch)

用一个新的仓库副本复测这一行。先运行资产准备脚本，再在 CUDA Python 环境中安装上面对应版本的 MuJoCo、Warp、MuJoCo Warp、PyTorch 及 [训练其他依赖](MUSA.md)。在该副本根目录运行：

```bash
git apply docs/musa/e24-cuda-warp36.patch
export PYTHONPATH="$PWD/src:$PWD/scripts/musa" OMP_NUM_THREADS=1
python -c 'import runpy, sys, torch; from pathlib import PosixPath; torch.serialization.add_safe_globals([(PosixPath, "pathlib.PosixPath")]); runpy.run_path("scripts/musa/benchmark_e24_training.py", run_name="__main__")' \
    --output logs/benchmark-e24-rtx4090d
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

## RTX 4090 D 运行 NJU 原生 CUDA 训练

在同一张 RTX 4090 D 上用 NJU v1.1 固定提交的原生训练代码复测。输入仍是同一份 e24 权重和闪身步，使用 4096 个环境、相同批量和更新次数。三个窗口各含 20,480 个环境转移和两次学习更新。原生训练开启 `torch.compile` 和 TF32，使用 mjlab 与 MuJoCo Warp 3.16。这组结果反映原生 CUDA 软件栈在该机器上的完整训练表现。[NJU 原训练配方](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/blob/f8f60d7bbdba68468c050ef100af02d752ca238e/scripts/train/train_lean35kfs_e24.sh)

| 窗口 | 总耗时（秒） | 环境转移/秒 |
|---|---:|---:|
| 第 42 步后至第 47 步后 | 2.099 | 9,758 |
| 第 47 步后至第 52 步后 | 1.714 | 11,945 |
| 第 52 步后至第 57 步后 | 1.640 | 12,491 |

中位数为 **11,945 个环境转移/秒**，即 **0.857 秒/次更新**（含采样）。同一张 RTX 4090 D 使用适配版循环时为 **4,134 个环境转移/秒**，S4000 使用适配版循环时为 **1,077 个环境转移/秒**。原生栈相对同卡适配版为 **2.89 倍**，相对 S4000 适配版为 **11.10 倍**。两卡使用相同适配版循环的结果是上文的 **3.84 倍**。原生第 50 步的在线世界模型误差诊断计入第二段。首次学习更新、之前的编译与预热，以及末次权重落盘均在计时窗口之外。每 500 ms 采样得到的单进程显存峰值为 **19,700 MiB**。[原生 CUDA 计时与配置](musa/perf-rtx4090d-native-training.json)

这次原生测量用 Python 3.12.16、PyTorch 2.14.1+cu126、NVIDIA Warp 1.18.0+cu12、MuJoCo 3.16.0、MuJoCo Warp 3.16.0 与 NJU 锁定的 mjlab 提交。4090 D 当时的驱动为 570.211.01，PyTorch 与 Warp 使用与该驱动兼容的 CUDA 12 构建。在原生 NJU v1.1 副本按其发布说明准备模型、打包动作库和重置文件。激活 CUDA Python 环境后，在适配版仓库根目录执行以下命令，输出目录用新名称。[NJU v1.1 模型与数据](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/releases/tag/v1.1) · [计时脚本](../scripts/musa/benchmark_cuda_e24_training.py)

```bash
OMP_NUM_THREADS=1 python scripts/musa/benchmark_cuda_e24_training.py \
    --repo /path/to/nju-v1.1 --output logs/benchmark-e24-native
```

## 已有的 NVIDIA 参考结果

NJU v1.1 报告，单张 RTX 5090 在 4096 个环境下的仿真吞吐约为 **20 万个环境步/秒**。其仿真基准使用随机动作推进环境。本页 S4000 的 5,349 个转移/秒还计入策略前向和写回放，1,077 个转移/秒还计入学习更新。这三项的计时范围不同。上文的跨卡倍率来自同一项实测基准。[NJU 吞吐结果](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/blob/v1.1/docs/METHOD.md#results) · [NJU 仿真计时脚本](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/blob/v1.1/scripts/bench_sim_speed.py)
