# SuperMimic-MUSA

[中文](README.md) · English

Run parallel Unitree G1 simulation, policy training, and inference on a single Moore Threads MTT S4000. The flash-step experiment starts from e24 and completes 96 more policy updates.

## Training throughput and inference

| Single-GPU benchmark | MTT S4000 | RTX 4090 D | 4090 D / S4000 |
|---|---:|---:|---:|
| **Full training (environment transitions/s)** | **1,077** | **4,134** | **3.84×** |
| Collection (environment transitions/s) | 5,349 | 45,782 | 8.56× |
| Learner update (s/update, lower is better) | 7.228 | 2.170 | 3.33× |
| Single-sample policy latency (ms, lower is better) | 0.574 | 0.200 | 2.87× |
| Batched policy inference (samples/s, batch 4,096) | 571,860 | 1,770,939 | 3.10× |

Both GPUs ran full training with the same ported loop, e24 recipe, and 4,096 G1 environments. Collection includes inference, physics, resets, and replay writes. The separate learner and inference benchmarks use eager FP32. Ratios compare throughput for each operation. [Protocol, raw timings, and reproduction commands](docs/MUSA_PERFORMANCE.md)

## Three-way video comparison

[![Original dance video, NJU-retargeted G1 reference, and S4000 closed-loop motion](docs/musa/g1-comparison-preview.gif)](https://raw.githubusercontent.com/JiashengLiu/SuperMimic-MUSA/main/docs/musa/g1-comparison.mp4)

From left to right are the **original dance video, the NJU-retargeted G1 reference, and the S4000 policy in closed-loop simulation**. The original footage is taken from the left pane of the NJU demo and aligned at 2.98 s on the simulation clock without changing its speed. The left pane labels the G1-specific transitions at the beginning and end. [Download the full MP4 (21.92 s of motion)](https://raw.githubusercontent.com/JiashengLiu/SuperMimic-MUSA/main/docs/musa/g1-comparison.mp4) · [Source footage](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/releases/tag/v1.1)

## Flash-step tracking results

| Policy | Closed-loop steps | Full-clip normalized return ↑ | G2 joint RMSE ↓ | G2 speed-limit triggers |
|---|---:|---:|---:|---:|
| e24 baseline | 1,096 / 1,096 | 0.7562 | 0.2434 rad | 0 |
| S4000, simplified recipe, 96 updates | 724 / 1,096 | 0.3064 | 0.3883 rad | 1 |
| **S4000, e24 recipe, 96 updates** | **1,096 / 1,096** | **0.7524** | **0.2464 rad** | **0** |

The S4000 run with the e24 recipe records zero falls and zero speed-limit triggers in the separate G2 test. Joint RMSE is **1.25%** above the e24 baseline, within the predefined **10%** tolerance. [Raw closed-loop results](docs/musa/g1-comparison.json) · [G2 criteria and evaluation](docs/MUSA_EVAL.md)

## S4000 environment and installation

Full training and the commands below use one MTT S4000 (48 GiB). The tested image has Ubuntu 22.04 x86_64, Python 3.10.12, Moore Threads driver `5.2.0-server`, MUSA Toolkit 5.2.0, PyTorch `2.11.0.post1`, and `torch_musa` `2.11.0.post1+b431668`. On AutoDL, select an S4000 development image with the MUSA compiler and PyTorch MUSA. On your own machine, install the matching driver and development tools first. The commands use Bash, Git, curl, a C/C++ compiler, and Python's `virtualenv`. [Vendor SDK](https://developer.mthreads.com/resources/musa-sdk) · [PyTorch MUSA installation](https://github.com/MooreThreads/torch_musa#installation)

```bash
git clone https://github.com/JiashengLiu/SuperMimic-MUSA.git
cd SuperMimic-MUSA
mthreads-gmi
python -c 'import torch, torch_musa; print(torch.musa.get_device_name(0), torch.ones(3, device="musa:0").sum().item())'
python -m virtualenv --system-site-packages .venv-warp-musa
source .venv-warp-musa/bin/activate
export PATH="/usr/local/musa/bin:$PATH" PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1
bash scripts/musa/install_warp.sh "$PWD/build/warp-s4000"
python -m pip install pytest
python scripts/musa/prepare_assets.py
python -m pytest -q -rs tests/test_warp_musa_physics.py
```

The device check should print S4000 and `3.0`. The installer builds Warp-MUSA 1.12.0 and MuJoCo Warp MUSA 3.6.0 for the S4000 architecture (`mp_22`) with MuJoCo 3.5.0. Once the physics test reports `1 passed`, use the guide’s `--checkpoint-training` command to reproduce the 96 updates. [Training, independent replay, and full installation guide](docs/MUSA.md)

## Sources and license

[SuperMimic paper](https://arxiv.org/abs/2610.28480) · [HybridRobotics](https://github.com/HybridRobotics/supermimic) · [NJU SuperMimic-Repro-Sim2Real v1.1](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/tree/v1.1) · [Yuxi Liu's SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced) · [BibTeX](docs/REFERENCES.md)

Code is distributed under the [MIT License](LICENSE). [Third-party notices](LICENSES/THIRD_PARTY_NOTICES.md)

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the [BONES Motion Capture Dataset License Agreement](https://bones.studio/info/seed-license).
