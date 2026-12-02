"""对 e24 原训练入口中的世界模型、策略和价值网络更新计时，CPU MuJoCo 提供回放。"""

import argparse
import hashlib
import json
import statistics
import sys
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path, PosixPath
from unittest.mock import patch

import mujoco
import torch

from supermimic.imagination.policy_trainer import PolicyTrainer
from supermimic.scripts import train_musa
from supermimic.world_model.wm_trainer import WorldModelTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--fail-reset-list", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, help="覆盖两种学习器的批量。原配方分别为 2048 和 4096")
    parser.add_argument("--horizon", type=int, help="覆盖策略想象步数，原配方为 32")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output 需要新目录")
    backend_name = args.device.split(":")[0]
    if backend_name == "musa":
        import torch_musa

        runtime = torch_musa.__version__
        matmul = torch.musa.matmul
        torch.backends.mudnn.allow_tf32 = False
    elif backend_name == "cuda":
        runtime = torch.version.cuda
        matmul = torch.backends.cuda.matmul
    elif backend_name == "cpu":
        runtime, matmul = None, None
    else:
        parser.error("--device 仅支持 cpu、cuda:N 和 musa:N")
    dev = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")
    if matmul is not None:
        matmul.allow_tf32 = False
        backend = getattr(torch, backend_name)
        backend.set_device(dev)
        synchronize = backend.synchronize
    else:
        backend = None
        synchronize = lambda: None
    torch.set_num_threads(1)
    root = args.assets
    checkpoint = root / "deploy_artifacts/ckpts/e24_0355000.pt"
    with checkpoint.open("rb") as f:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(chunk)
    ck_hash = checksum.hexdigest()
    if ck_hash != "657222939a463a0e7889ee9130cc17a4962640f038a13724fbe6322fced4824d":
        parser.error("检查点 SHA-256 与 NJU v1.1 发布的 e24 不符")
    recipe = ["--device", str(dev), "--physics", "cpu", "--num-envs", "8",
              "--checkpoint-training", "--iterations", "52", "--output", str(args.output),
              "--init-from", str(checkpoint),
              "--xml", str(root / "data/mjlab/g1.xml"),
              "--deploy-config", str(root / "deploy_artifacts/e24_0355000/deploy_config.json"),
              "--motion", str(root / "data/npz/lean35kfs_only/shanshen_duosuomao_lean35kfs_pad2.npz"),
              "--real-reset-file", str(root / "data/real_reset/lean35kfs_landing_real_e22e23.npz"),
              "--fail-reset-list", str(args.fail_reset_list)]
    for name, value in (("--batch-size", args.batch_size), ("--horizon", args.horizon)):
        if value is not None:
            recipe.extend([name, str(value)])
    times = {"world_model": [], "actor_critic": []}

    def timed(original, name):
        def wrapped(trainer, buffer):
            synchronize()
            start = time.perf_counter()
            metrics = original(trainer, buffer)
            synchronize()
            times[name].append(time.perf_counter() - start)
            return metrics
        return wrapped

    # Python 3.13 改变了 PosixPath 的模块路径。e24 在 Python 3.12 保存。
    paths = (torch.serialization.safe_globals([(PosixPath, "pathlib.PosixPath")])
             if sys.version_info >= (3, 13) else nullcontext())
    with (paths, patch.object(sys, "argv", [sys.argv[0], *recipe]),
          patch.object(WorldModelTrainer, "update", timed(WorldModelTrainer.update, "world_model")),
          patch.object(PolicyTrainer, "update", timed(PolicyTrainer.update, "actor_critic"))):
        train_musa.main()
    if any(len(t) != 5 for t in times.values()):
        raise RuntimeError("预期两种学习器各更新 5 次")
    totals = [wm + ac for wm, ac in zip(times["world_model"][1:], times["actor_critic"][1:])]
    report = dict(utc=datetime.now(timezone.utc).isoformat(), device=str(dev),
                  gpu=backend.get_device_name(dev) if backend else None, num_envs=8,
                  torch=torch.__version__, runtime=runtime, mujoco=mujoco.__version__,
                  checkpoint_sha256=ck_hash, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  torch_float32_precision=torch.get_float32_matmul_precision(),
                  matmul_tf32=matmul.allow_tf32 if matmul is not None else None,
                  peak_memory_bytes=backend.max_memory_allocated(dev) if backend else None,
                  args=recipe, update_iterations=[42, 44, 47, 49, 52], seconds=times,
                  timed_learners_combined_seconds=totals, median_seconds_per_update=statistics.median(totals),
                  timing="single-device eager learner updates only; first update discarded; 8 CPU MuJoCo environments supply replay")
    with (args.output / "learner-throughput.json").open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps(report["timed_learners_combined_seconds"]))


if __name__ == "__main__":
    main()
