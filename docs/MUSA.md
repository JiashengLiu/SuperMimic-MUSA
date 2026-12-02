# SuperMimic 在摩尔线程 MTT S4000 上的训练与回放

本版将 SuperMimic 的 G1 仿真和学习适配到摩尔线程 S4000。可选择在同一卡上运行 Warp-MUSA 物理与 PyTorch 学习，或使用原生 CPU MuJoCo 采样。两种方式共用策略、回放、可微运动学、世界模型和 BPTT actor–critic。支持从零训练、用发布权重微调和断点恢复。独立的 G2 回放使用 Unitree 场景，在 CPU 上推进物理并逐帧核对 MUSA 策略。[基线源码](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/tree/f8f60d7bbdba68468c050ef100af02d752ca238e)

## 1. 准备环境

实测配置为 Ubuntu 22.04 x86_64、Python 3.10.12、单张 MTT S4000（48 GiB）、驱动 `5.2.0-server`、PyTorch `2.11.0.post1` 和 `torch_musa` `2.11.0.post1+b431668`。要复现首页的全 GPU 训练，只需按[首页快速安装](../README.md#s4000-环境与安装)创建 `.venv-warp-musa`。下面的 `.venv-musa` 用于 CPU 物理采样或独立 G2 回放。先选择能在当前系统 Python 中导入这两个包的摩尔线程镜像，或按厂商说明配置匹配的驱动和 PyTorch。在本版源码根目录执行以下命令。[torch_musa 官方项目](https://github.com/MooreThreads/torch_musa)

```bash
mthreads-gmi
python -c 'import torch, torch_musa; print(torch.musa.get_device_name(0), torch.ones(3, device="musa:0").sum().item())'
python -m virtualenv --system-site-packages .venv-musa
source .venv-musa/bin/activate
python -m pip install 'mujoco==3.17.0' 'numpy==1.25.0' 'scipy==1.15.3' 'onnxruntime==1.23.2' 'tyro==1.0.17' 'pandas==2.3.3' tqdm
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
python -m supermimic.scripts.train_musa --help
```

第一条 Python 检查应输出设备名和 `3.0`。系统自带 `venv` 时也可以用 `python -m venv --system-site-packages .venv-musa` 创建环境。新开终端需要重新激活环境并设置 `PYTHONPATH`。根目录的 `uv.lock` 对应上游 Python 3.12 / CUDA 环境。

**要把物理仿真也放在 S4000 上**，再创建单独的虚拟环境，在其中构建 `mp_22` 版本的 Warp-MUSA 1.12.0 和 MuJoCo Warp MUSA 3.6.0。这个环境使用 MuJoCo 3.5.0。独立 G2 回放使用上面的 3.17.0 环境。以下命令在仓库根目录执行，机器需有 MUSA Toolkit 5.2.0、C/C++ 编译工具、curl，且 `/usr/local/musa/bin/mcc` 可用。[厂商 Warp 源码](https://github.com/MooreThreads/warp-musa/tree/b8c38aa9311704cecb436a731274842f742f5c8d) · [厂商 MuJoCo Warp 源码](https://github.com/MooreThreads/mujoco_warp_musa/tree/f6888062fc059b2e98cc8434b09a34e6fef54e12)

```bash
deactivate
python -m virtualenv --system-site-packages .venv-warp-musa
source .venv-warp-musa/bin/activate
export PATH="/usr/local/musa/bin:$PATH"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
bash scripts/musa/install_warp.sh "$PWD/build/warp-s4000"
python -m pip install pytest
```

发布脚本已在这台 S4000 的全新虚拟环境和空构建目录中从源码安装成功，随后通过了 G1 离地、接触和分环境重置测试。脚本校验两个源码包和 LLVM 的 SHA-256，重跑时可复用构建目录。运行训练时，适配层会关闭在本机 G1 碰撞内核上触发崩溃的可选编译插件，并为这组编译设置使用独立缓存。首次执行需要等待内核编译。

## 2. 获取示例模型与动作

```bash
python scripts/musa/prepare_assets.py
```

脚本只写入下面命令所用的七个文件，逐个校验 SHA-256，重复执行会复核已有文件。如果已经下载了官方压缩包，执行 `python scripts/musa/prepare_assets.py --archive /path/to/e24_0355000_lean35kfs.tar.gz`，脚本仍会按需获取固定版本的训练机器人 XML。权重和第三方机器人资产由各自上游分发，仓库保留原有的版权、数据和引用说明。[v1.1 发布页](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/releases/tag/v1.1) · [第三方声明](../LICENSES/THIRD_PARTY_NOTICES.md)

训练的 `data/npz/lean35kfs_only/*.npz` 含逐帧关节和刚体状态。部署回放的 `deploy_artifacts/clips/*.npz` 是同一段动作的目标表。e24 发布策略专用于这一段动作。

## 3. 在 S4000 上训练

下面这个 Bash 例子从头建模，以两个仿真环境采样 6 步。前 3 步填充回放，后 3 步各执行一次世界模型、策略和价值网络更新。这个规模适合核对环境、数值和检查点。

```bash
source .venv-musa/bin/activate
train_args=(
  --xml data/mjlab/g1.xml
  --deploy-config deploy_artifacts/e24_0355000/deploy_config.json
  --motion data/npz/lean35kfs_only/shanshen_duosuomao_lean35kfs_pad2.npz
  --device musa:0 --num-envs 2 --warmup 3 --wm-window 2 --batch-size 4 --horizon 2
)
python -m supermimic.scripts.train_musa "${train_args[@]}" \
  --iterations 6 --output logs/musa-smoke
python -m supermimic.scripts.train_musa "${train_args[@]}" \
  --resume logs/musa-smoke/ckpt_latest.pt --iterations 12 --output logs/musa-resumed
```

上述两条命令默认由 CPU 采样。在已安装 Warp-MUSA 的环境中，加上 `--physics warp-musa` 即可将并行 G1 的物理步进也放到 S4000。以下命令使用同一份 XML、动作和奖励，`qpos`、`qvel` 和控制张量与 PyTorch 共享显存。首次运行先以 2 个环境检查数值。

```bash
source .venv-warp-musa/bin/activate
export PATH="/usr/local/musa/bin:$PATH"
python -m pytest -q -s tests/test_warp_musa_physics.py
python -m supermimic.scripts.train_musa "${train_args[@]}" --physics warp-musa \
  --iterations 6 --output logs/warp-musa-smoke
```

`--resume` 恢复三个网络、三个 Adam 优化器及训练计数。每次启动重新采样回放，`--iterations` 表示含已完成步数在内的总步数。每个运行目录保存 `ckpt_latest.pt`。

要基于 e24 开始新的训练，使用以下命令。`--init-from` 严格载入兼容的世界模型、策略和价值网络，默认以新的优化器和训练计数开始更新。

```bash
source .venv-musa/bin/activate
python -m supermimic.scripts.train_musa "${train_args[@]}" \
  --init-from deploy_artifacts/ckpts/e24_0355000.pt --iterations 6 --output logs/musa-e24
```

要继承南京复现仓库 v1.1 的 e24 微调配置，使用 `--checkpoint-training`。以下命令在同一动作上从 `e24_0355000.pt` 继续训练 96 次更新。显式传入 `--num-envs`、`--batch-size`、`--warmup`、`--wm-window` 或 `--horizon` 会改变相应实验条件。做结果对比时使用独立输出目录，保留这些覆盖参数。[e24 发布配方](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/blob/v1.1/scripts/train/train_lean35kfs_e24.sh)

```bash
source .venv-warp-musa/bin/activate
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 PATH="/usr/local/musa/bin:$PATH"
python -m supermimic.scripts.train_musa --physics warp-musa --device musa:0 \
  --xml data/mjlab/g1.xml --deploy-config deploy_artifacts/e24_0355000/deploy_config.json \
  --motion data/npz/lean35kfs_only/shanshen_duosuomao_lean35kfs_pad2.npz \
  --init-from deploy_artifacts/ckpts/e24_0355000.pt --checkpoint-training \
  --iterations 279 --output logs/musa-e24-inherited96
```

| 配置 | e24 继承模式的行为 |
|---|---|
| 训练器 | 4096 个环境，回放每环境 1000 步。恢复三个网络、三个 Adam 优化器和分箱采样统计。恒定学习率 `1e-5`，40 个采样步预热，每采样步累计 0.4 次更新。世界模型窗口 8 步，每次优化用 10 批 × 2048，策略展开 32 步、批量 4096，价值网络每次 5 轮 × 4 批。 |
| 动作和重置 | 准备脚本校验的原始 NPZ 以 e24 紧凑模式 fp16 载入。按回报对 1 秒分箱采样，使用原失败帧 CSV 和 3 秒失败窗口，以 20% 概率覆盖为 87 个实机状态之一。按源配置扰动初始姿态、关节和速度。 |
| 奖励和观测 | 腰部耦合、腰 roll 硬限位及标称软限位，倾角和偏航角速度惩罚，想象展开中的膝速、力矩惩罚。75% 的回合模拟 IMU 饱和，物理采样和想象展开均切换对应的策略观测。 |
| 域随机化 | 启动时采样躯干质心偏置，回合重置时采样足底摩擦、编码器偏置、关节刚度、躯干质量、腰阻尼和摩擦、动作延迟，在指定参考帧范围施加随机骨盆扰动。 |

`--iterations` 和日志中的 `iteration` 以此适配训练任务为起点。检查点另外记录 `source_iteration`。上游第 355000 步公开权重对应的三个 Adam 计数都随权重载入。`--resume` 能从本入口生成的继承模式检查点自动恢复相同模式，重新预热回放。S4000 上物理推进和网络梯度计算在加速卡执行。每次重置在 CPU 更新随机化的 MuJoCo 模型常量。已结束回合的长度最多为 500 个控制步，其折扣回报在 CPU 执行 float64 逆序累积求和，随后传回卡上更新采样分布。这样保留原始求和精度，并兼容当前 MUSA 运行时。

这套运行方式使用 Warp-MUSA 和 PyTorch eager。训练环境用当前步的 `qpos`、`qvel` 计算刚体运动学量。南京版依赖的 mjlab 在计算奖励和终止判据后刷新派生刚体状态，两者在这些判据的观测时刻上可能相差一个物理子步。CUDA 与 MUSA 的逐步数值、采样顺序、物理接触轨迹和最终训练效果需分别对照。南京团队用于训练 e24 的第 342000 步父模型未公开，公开权重适用于继续微调。

如有自己的 G1 动作，可在第一个环境中按上游 29 关节 CSV 格式转换为 50 Hz 训练 NPZ。下例的输入为 30 Hz。再把 `--motion` 指向输出文件，可同时给多个训练 NPZ。

```bash
source .venv-musa/bin/activate
python scripts/data/csv_to_npz_batch.py --xml data/mjlab/g1.xml \
  --input-dir motions/custom_dance --pattern shanshenbu.csv \
  --output-dir data/npz/custom --input-fps 30 --workers 1
```

前述轻量训练命令使用平地、固定物理参数和均匀起始帧。每次更新各执行一个世界模型、策略和价值网络 minibatch，适合检查反向传播和断点恢复。两种模式均使用 29 自由度 G1 和 50 Hz 控制。

## 4. 在 Unitree 场景回放及校验策略

首次回放前，在仓库根目录准备公开的 Unitree G1 模型。训练使用的 mjlab XML 与此处的 Unitree 场景来自两个项目。

```bash
source .venv-musa/bin/activate
mkdir -p data
git clone --filter=blob:none --no-checkout https://github.com/unitreerobotics/unitree_mujoco.git data/unitree_mujoco
git -C data/unitree_mujoco sparse-checkout set unitree_robots/g1
git -C data/unitree_mujoco checkout --detach 1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d
export G1_UNITREE_XML="$PWD/data/unitree_mujoco/unitree_robots/g1/scene_29dof.xml"
python scripts/deploy/sim2sim_musa.py --device musa:0 --check-onnx
```

该命令执行 v1.1 的一组标称 G2 ground 配置。PyTorch MUSA 策略控制仿真，每帧同一组观测也送给 ONNX Runtime CPU，汇总 29 维动作的最大绝对误差。误差须小于 `1e-4`，同时要求完成整段动作、零跌倒和零触发中止的控制步。该用例覆盖单一物理配置。查看自己的策略可执行 `python scripts/deploy/sim2sim_musa.py --device musa:0 --checkpoint logs/musa-e24/ckpt_latest.pt`。新策略配合相应的动作和机器人配置单独评测。

## 5. S4000 实测结果

用 4096 个环境按 e24 配置续训 96 次后，闪身步在 G2 和论文作者环境都跑完了 1096 步。完整对照见[单动作验收结果](MUSA_EVAL.md#单卡续训后的实测对照)。

**全 GPU 训练。** 在 32 个并行 G1 环境中，以 e24 权重初始化，运行 24 个控制步，每步 4 个物理子步，共采样 768 个环境转换。前 6 步预热，随后完成 18 次世界模型、策略和价值网络更新。最后一次世界模型损失为 7.58457，策略梯度范数为 0.48390。再次加载检查点并运行到第 32 步，累计完成 20 次更新，世界模型损失为 5.24262。可在 Warp-MUSA 环境复测。

```bash
source .venv-warp-musa/bin/activate
export PATH="/usr/local/musa/bin:$PATH"
gpu_args=(
  --physics warp-musa --device musa:0 --num-envs 32 --batch-size 32
  --warmup 6 --wm-window 3 --horizon 4 --xml data/mjlab/g1.xml
  --deploy-config deploy_artifacts/e24_0355000/deploy_config.json
  --motion data/npz/lean35kfs_only/shanshen_duosuomao_lean35kfs_pad2.npz
)
python -m supermimic.scripts.train_musa "${gpu_args[@]}" --iterations 24 \
  --init-from deploy_artifacts/ckpts/e24_0355000.pt --output logs/warp-musa-32
python -m supermimic.scripts.train_musa "${gpu_args[@]}" --iterations 32 \
  --resume logs/warp-musa-32/ckpt_latest.pt --output logs/warp-musa-32-resumed
```

物理回归在同一份 MuJoCo 3.5.0 模型上独立推进 CPU 和 S4000 各 4 个子步。一次离地测试的 `qpos / qvel` 最大绝对误差为 `7.21e-9 / 3.31e-7`，一次着地测试为 `1.01e-7 / 2.07e-5`。只重置环境 0 时，环境 1 的位置和速度逐项相同。该测试的通过阈值分别是 `1e-4` 和 `1e-3`。

**独立回放。** 2026-12-02 在同一台单卡实例上测试。策略使用公开的 `e24_0355000.pt`，参考动作为 `shanshen_duosuomao_lean35kfs_pad2`（1097 帧）。独立 Unitree 场景由 CPU MuJoCo 3.17.0 推进，使用标称增益、零延迟、摩擦系数 1、零额外负载。两行分别运行整段闭环，每一行的 ONNX 对照都使用该行实测到的观测。[完整 G2 输出](musa-g2.json)

| 策略设备 | 完成控制步 | 跌倒 / 触发中止步数 | 关节跟踪 RMSE（rad） | 峰值倾角误差 | 对 ONNX CPU 的最大动作绝对误差 |
|---|---:|---:|---:|---:|---:|
| MTT S4000，`musa:0` | 1096 / 1096 | 0 / 0 | 0.243374 | 7.87890° | 7.63 × 10⁻⁶ |
| 同机 CPU，`--device cpu` | 1096 / 1096 | 0 / 0 | 0.243373 | 7.87887° | 1.14 × 10⁻⁵ |

从零训练到第 6 个采样步时，三个优化器各更新 3 次。恢复同一组权重后运行到第 12 步，各累计更新 6 次。比较两份检查点，世界模型、策略和价值网络参数的最大绝对变化量分别为 `6.029e-4`、`5.115e-4`、`6.015e-4`。该验证覆盖单卡训练、权重落盘和恢复。表中的闭环表现来自上游发布模型。

从 e24 的第 355000 步检查点开始微调后，三个新优化器各执行了 3 步。相对发布权重，世界模型、策略和价值网络参数的最大绝对变化量分别为 `6.010e-4`、`6.003e-4`、`6.007e-4`。将这份新检查点送入同一标称 G2 场景，仿真运行了 699 个控制步后跌倒，2 步触发中止判据，峰值倾角误差 20.16°；该短训检查点未通过闭环验收。复现表中结果应选择原始发布权重。

同一镜像中的以下 19 项回归均通过。可在安装 `pytest` 后复测。

```bash
python -m pytest -q tests/test_musa_collector.py \
  tests/test_world_model.py::test_state_spec_identity_and_errors \
  tests/test_imagination.py::test_gae_targets_match_hand_computation \
  tests/test_g1_fk.py::test_rotvec_round_trip tests/test_tilt_hinge.py \
  tests/test_joint_vel_hinge.py tests/test_sim2sim_peaks.py tests/test_deploy_imu_model.py
```
