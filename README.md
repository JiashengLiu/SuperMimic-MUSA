# SuperMimic-MUSA

中文 · [English](README_EN.md)

在单张摩尔线程 MTT S4000 上运行 Unitree G1 的并行物理仿真、策略训练和推理。闪身步实验从 e24 权重续训了 96 次策略更新。

## 吞吐与推理性能

| 单卡实测 | MTT S4000 | RTX 4090 D | 4090 D / S4000 |
|---|---:|---:|---:|
| **完整训练（环境转移/秒）** | **1,077** | **4,134** | **3.84×** |
| 采样阶段（环境转移/秒） | 5,349 | 45,782 | 8.56× |
| 学习更新（秒/次，越低越好） | 7.228 | 2.170 | 3.33× |
| 策略单样本延迟（ms，越低越好） | 0.574 | 0.200 | 2.87× |
| 策略批量推理（样本/秒，批量 4096） | 571,860 | 1,770,939 | 3.10× |

完整训练使用相同的适配版训练循环、e24 配方和 4096 个 G1 环境，计入采样和学习。采样包括策略推理、物理、重置与回放写入。单独的学习和推理基准使用 eager FP32。倍率按对应操作的吞吐计算。[测试条件、原始计时和复测命令](docs/MUSA_PERFORMANCE.md)

## 三栏视频对比

[![原始动作视频、NJU复现的 G1 重定向和 S4000 对齐配置闭环回放](docs/musa/g1-comparison-preview.gif)](https://raw.githubusercontent.com/JiashengLiu/SuperMimic-MUSA/main/docs/musa/g1-comparison.mp4)

从左到右是 **原始动作视频、NJU复现的 G1 重定向参考、S4000 对齐配置的闭环回放**。原视频取自 NJU 发布演示左栏，从仿真 2.98 秒开始按原速对齐。G1 特有的起始和收尾过渡在左栏标注。[下载完整 MP4（动作 21.92 秒）](https://raw.githubusercontent.com/JiashengLiu/SuperMimic-MUSA/main/docs/musa/g1-comparison.mp4) · [原视频来源](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/releases/tag/v1.1)

## 闪身步验收

| 权重 | 闭环完成步数 | 全片归一化回报 ↑ | G2 关节 RMSE ↓ | G2 速度中止 |
|---|---:|---:|---:|---:|
| e24 基线 | 1096 / 1096 | 0.7562 | 0.2434 rad | 0 |
| S4000 简化配置续训 96 次 | 724 / 1096 | 0.3064 | 0.3883 rad | 1 |
| **S4000 对齐配置续训 96 次** | **1096 / 1096** | **0.7524** | **0.2464 rad** | **0** |

对齐配置在独立 G2 测试中零跌倒、零速度中止，关节误差比 e24 基线高 **1.25%**，在预先设定的 **10%** 容差内。[原始闭环结果](docs/musa/g1-comparison.json) · [G2 判据与复现](docs/MUSA_EVAL.md)

## 在 S4000 上复现

实测使用 Linux、摩尔线程驱动 5.2.0-server、PyTorch MUSA 和 Warp-MUSA。安装环境后，运行 `python scripts/musa/prepare_assets.py` 下载并校验 e24 权重和动作，按指南中的 `--checkpoint-training` 命令续训。[S4000 安装、训练与回放](docs/MUSA.md) · [权重与动作来源](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/releases/tag/v1.1)

## 来源与许可

[SuperMimic 论文](https://arxiv.org/abs/2610.28480) · [HybridRobotics](https://github.com/HybridRobotics/supermimic) · [NJU SuperMimic-Repro-Sim2Real v1.1](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/tree/v1.1) · [Yuxi Liu 的 SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced) · [BibTeX](docs/REFERENCES.md)

源码按 [MIT 许可证](LICENSE) 分发。[第三方声明](LICENSES/THIRD_PARTY_NOTICES.md)

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the [BONES Motion Capture Dataset License Agreement](https://bones.studio/info/seed-license).
