"""使用发布版 e24 配方，计时 S4000 上 4096 个 G1 环境的采样和学习。"""

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import torch
import torch_musa

from benchmark_e24 import sha256
from supermimic.envs.native_mujoco import NativeMujocoEnv
from supermimic.imagination.policy_trainer import PolicyTrainer
from supermimic.scripts import train_musa
from supermimic.world_model.wm_trainer import WorldModelTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="存放计时和训练检查点的新目录")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = Path("deploy_artifacts/ckpts/e24_0355000.pt")
    train_args = ["--device", "musa:0", "--physics", "warp-musa", "--checkpoint-training",
                  "--init-from", str(checkpoint), "--iterations", "57", "--output", str(args.output),
                  "--xml", "data/mjlab/g1.xml", "--deploy-config", "deploy_artifacts/e24_0355000/deploy_config.json",
                  "--motion", "data/npz/lean35kfs_only/shanshen_duosuomao_lean35kfs_pad2.npz"]
    checkpoints = []
    iteration = 0
    num_envs = 0
    learning_start = 0.0
    env_step = NativeMujocoEnv.step
    wm_update = WorldModelTrainer.update
    policy_update = PolicyTrainer.update

    def counted_step(env, action):
        nonlocal iteration, num_envs
        iteration += 1
        num_envs = env.num_envs
        return env_step(env, action)

    def timed_wm_update(trainer, buffer):
        nonlocal learning_start
        torch.musa.synchronize()
        learning_start = time.perf_counter()
        return wm_update(trainer, buffer)

    def timed_policy_update(trainer, buffer):
        metrics = policy_update(trainer, buffer)
        torch.musa.synchronize()
        end = time.perf_counter()
        checkpoints.append((iteration, learning_start, end))
        return metrics

    # 保留训练入口的采样、更新、学习率与随机数消费顺序，仅在阶段边界同步、读时钟。
    with (patch.object(sys, "argv", [sys.argv[0], *train_args]),
          patch.object(NativeMujocoEnv, "step", counted_step),
          patch.object(WorldModelTrainer, "update", timed_wm_update),
          patch.object(PolicyTrainer, "update", timed_policy_update)):
        train_musa.main()
    iterations = [i for i, _, _ in checkpoints]
    if num_envs != 4096 or iterations != [42, 44, 47, 49, 52, 54, 57]:
        raise RuntimeError(f"计时窗口与 e24 调度不匹配：{num_envs} 个环境，更新步 {iterations}")

    windows = []
    for start in (0, 2, 4):
        first, middle, last = checkpoints[start:start + 3]
        samples = (last[0] - first[0]) * num_envs
        total = last[2] - first[2]
        learning = (middle[2] - middle[1]) + (last[2] - last[1])
        sampling = total - learning
        windows.append(dict(start_after_iter=first[0], end_after_iter=last[0], updates=2,
                            transitions=samples, wall_seconds=total, learner_seconds=learning,
                            sampling_and_bookkeeping_seconds=sampling, training_transitions_per_second=samples / total,
                            sampling_transitions_per_second=samples / sampling, updates_per_second=2 / total))
    report = dict(utc=datetime.now(timezone.utc).isoformat(), gpu=torch.musa.get_device_name(0),
                  torch=torch.__version__, torch_musa=torch_musa.__version__, num_envs=num_envs, args=train_args,
                  checkpoint_sha256=sha256(checkpoint), script_sha256=sha256(Path(__file__)), windows=windows,
                  medians={key: statistics.median(w[key] for w in windows)
                           for key in ("training_transitions_per_second", "sampling_transitions_per_second",
                                       "updates_per_second")})
    with (args.output / "training-throughput.json").open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps(report["medians"]), flush=True)


if __name__ == "__main__":
    main()
