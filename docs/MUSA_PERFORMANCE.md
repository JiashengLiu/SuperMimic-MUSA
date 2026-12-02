# 单张 MTT S4000 的 SuperMimic 训练与推理速度

用 NJU v1.1 发布的闪身步策略 `e24_0355000.pt` 续训，单张 S4000 在 4096 个 G1 环境中达到 **1,077 个环境转移/秒**，折合每次策略更新 **9.51 秒**（含采样）。只测这份策略的 GPU 前向时，单样本延迟为 **0.574 ms**。以下结果测于 2026-12-02，显卡为 48 GiB MTT S4000，驱动版本为 `5.2.0-server`，PyTorch 和 torch_musa 均为 `2.11.0.post1`。[训练计时](musa/perf-s4000-training.json) · [前向计时](musa/perf-s4000-inference.json)

## 4096 个并行环境的训练吞吐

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

策略从 930 维历史观测和 680 维目标产生 29 维动作。世界模型动力学 MLP 从 71 维状态特征、29 维动作和 33 维仿真参数产生 70 维状态增量。下表测量已驻留显卡的输入和权重一次前向的同步墙钟时间，可用于对照不同设备上的同一网络。[原始五轮耗时及输入校验值](musa/perf-s4000-inference.json)

| 批量 | 策略（ms/批） | 策略（样本/秒） | 动力学 MLP（ms/批） | 动力学 MLP（样本/秒） |
|---:|---:|---:|---:|---:|
| 1 | 0.574 | 1,743 | 0.389 | 2,567 |
| 256 | 2.185 | 117,138 | 1.322 | 193,650 |
| 4096 | 7.163 | 571,860 | 5.773 | 709,548 |

各组均用同一 e24 权重、NumPy PCG64 种子 42、PyTorch eager 推理模式和 FP32，并关闭 TF32。每组先预热 10 次并同步显卡，再测 5 轮，每轮 30 次前向，每次前向结束后同步。表中采用五轮耗时的中位数。权重加载、生成输入和主机到显卡传输均在计时前完成。每批最前面的至多 8 条输出通过 CPU FP32 对照（`atol=rtol=1e-4`），策略和动力学网络的最大绝对差分别为 1.10×10⁻⁵、1.89×10⁻⁴。[前向计时脚本](../scripts/musa/benchmark_e24.py)

在 MUSA 环境或安装了 CUDA PyTorch 的环境中，从仓库根目录选择对应的一条命令。两条命令使用相同的默认批量、种子和计时循环，脚本会核验公开权重的 SHA-256。当前表格仅含 S4000 实测，跨卡速比需取同一工作负载和批量的实测结果。

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1
checkpoint=deploy_artifacts/ckpts/e24_0355000.pt

# MUSA
.venv-musa/bin/python scripts/musa/benchmark_e24.py \
    --device musa:0 --checkpoint "$checkpoint" --output s4000-e24-inference.json

# CUDA（已激活 CUDA PyTorch 环境）
python scripts/musa/benchmark_e24.py \
    --device cuda:0 --checkpoint "$checkpoint" --output cuda-e24-inference.json
```

## 已有的 NVIDIA 参考结果

NJU v1.1 报告，单张 RTX 5090 在 4096 个环境下的仿真吞吐约为 **20 万个环境步/秒**。其仿真基准使用随机动作推进环境；本页的 5,349 个转移/秒还计入策略前向和写回放，1,077 个转移/秒还计入学习更新。这三项的计时范围不同。要计算 e24 的跨卡倍率，需要在 NVIDIA 卡上测同一动作、相同更新工作量和时间窗口。[NJU 吞吐结果](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/blob/v1.1/docs/METHOD.md#results) · [NJU 仿真计时脚本](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/blob/v1.1/scripts/bench_sim_speed.py)
