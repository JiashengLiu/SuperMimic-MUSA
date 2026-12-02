"""在原生 NJU CUDA 训练环境执行：python benchmark_cuda_e24_training.py --repo <NJU根目录> --output <新目录>。"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

SOURCE_ITER = 355000
EXPECTED = [42, 44, 47, 49, 52, 54, 57]
CKPT_SHA = "657222939a463a0e7889ee9130cc17a4962640f038a13724fbe6322fced4824d"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def recipe_arguments(recipe, checkpoint, output):
    # 让原配方的 bash 数组生成实际 argv。只将训练启动的最后两行换成输出参数。
    footer = 'mkdir -p logs\nexec uv run sm-train "${args[@]}" "$@"'
    script = recipe.read_text().rstrip()
    if not script.endswith(footer):
        raise ValueError("NJU e24 启动形式与已核查版本不同，请检查原配方。")
    source = script.removesuffix(footer) + r"""printf '%s\0' "${args[@]}" "$@" """
    env = dict(os.environ, PARENT_CKPT=str(checkpoint), RUN_NAME="training", TOTAL_ITERS="355057", MAX_HOURS="3.5")
    argv = subprocess.check_output(["bash", "-c", source, str(recipe), "--log-root", str(output)], env=env)
    return [os.fsdecode(x) for x in argv.rstrip(b"\0").split(b"\0")]


def make_windows(points, num_envs):
    if num_envs != 4096 or [p[0] for p in points] != EXPECTED:
        raise ValueError(f"e24 计时调度不符：环境 {num_envs}，采样步 {[p[0] for p in points]}")
    windows = []
    for start in (0, 2, 4):
        first, mid, last = points[start:start + 3]
        total = last[2] - first[2]
        learning = mid[2] - mid[1] + last[2] - last[1]
        sampling = total - learning
        samples = (last[0] - first[0]) * num_envs
        if not 0 < learning < total:
            raise ValueError("学习耗时与总墙钟不一致")
        windows.append(dict(start_after_iter=first[0], end_after_iter=last[0], updates=2,
                            transitions=samples, wall_seconds=total, learner_seconds=learning,
                            sampling_and_bookkeeping_seconds=sampling, training_transitions_per_second=samples / total,
                            sampling_transitions_per_second=samples / sampling, updates_per_second=2 / total))
    return windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, help="默认使用 NJU 根目录内发布的 e24")
    opts = parser.parse_args()
    repo, output = opts.repo.resolve(), opts.output.resolve()
    recipe = repo / "scripts/train/train_lean35kfs_e24.sh"
    checkpoint = opts.checkpoint.resolve() if opts.checkpoint else repo / "deploy_artifacts/ckpts/e24_0355000.pt"
    if digest(checkpoint) != CKPT_SHA:
        parser.error("e24 权重 SHA-256 与 NJU v1.1 不符")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("该基准只测单卡")
    argv = recipe_arguments(recipe, checkpoint, output)
    os.chdir(repo)
    sys.path.insert(0, str(repo / "src"))

    import torch
    from supermimic.scripts import train
    from supermimic.training.loop import Trainer

    output.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    card = torch.cuda.get_device_properties(0)
    smi = shutil.which("nvidia-smi")
    driver = None
    if smi:
        rows = subprocess.run([smi, "--query-gpu=driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True)
        driver = sorted(set(rows.stdout.splitlines())) if rows.returncode == 0 else None
    packages = {}
    for name in ("torch", "warp-lang", "mujoco-warp", "mujoco", "mjlab"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    revision = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    report = dict(utc=datetime.now(timezone.utc).isoformat(), host=platform.node(), os=platform.platform(),
                  python=platform.python_version(), cpu_affinity=sorted(os.sched_getaffinity(0)),
                  gpu=card.name, device_memory_total_bytes=card.total_memory, torch=torch.__version__,
                  runtime_cuda=torch.version.cuda, nvidia_driver=driver, packages=packages,
                  recipe_revision=revision.stdout.strip() if revision.returncode == 0 else None,
                  recipe_sha256=digest(recipe), script_sha256=digest(Path(__file__).resolve()),
                  loop_sha256=digest(repo / "src/supermimic/training/loop.py"), checkpoint_sha256=CKPT_SHA,
                  args=argv, source_iteration=SOURCE_ITER)
    points, online = [], []
    native_run = Trainer.run

    def cuda_matmul_precision():
        try:
            return torch.backends.cuda.matmul.fp32_precision
        except (AttributeError, RuntimeError):
            # Older or mixed precision API states can reject the optional metadata query.
            return None

    def measured_run(trainer):
        original_wm = trainer.wm_trainer.update
        original_policy = trainer.policy_trainer.update
        original_online = trainer.wm_trainer.online_error
        n = trainer.env.num_envs
        if trainer.start_iteration != SOURCE_ITER or n != 4096:
            raise ValueError(f"起始步或环境数不符：{trainer.start_iteration}, {n}")
        start = 0.0

        def timed_wm(*args, **kwargs):
            nonlocal start
            torch.cuda.synchronize()
            start = time.perf_counter()
            return original_wm(*args, **kwargs)

        def timed_policy(*args, **kwargs):
            metrics = original_policy(*args, **kwargs)
            torch.cuda.synchronize()
            points.append((trainer.iteration - SOURCE_ITER, start, time.perf_counter()))
            return metrics

        def track_online(*args, **kwargs):
            online.append(trainer.iteration - SOURCE_ITER)
            return original_online(*args, **kwargs)

        report.update(num_envs=n, wm_compile=trainer.cfg.wm_trainer.compile,
                      policy_compile=trainer.cfg.policy_trainer.compile, cuda_matmul_precision=cuda_matmul_precision(),
                      native_log_interval=trainer.cfg.schedule.log_interval, source_num_updates=trainer.num_updates)
        with (patch.object(trainer.wm_trainer, "update", timed_wm),
              patch.object(trainer.policy_trainer, "update", timed_policy),
              patch.object(trainer.wm_trainer, "online_error", track_online)):
            native_run(trainer)
        if trainer.num_updates - report["source_num_updates"] != 7:
            raise RuntimeError("原生训练器实际更新数与预定 7 次不符")

    with tempfile.TemporaryFile(mode="w+") as memory_log:
        monitor = subprocess.Popen([smi, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits",
                                    "--loop-ms=500"], stdout=memory_log, stderr=subprocess.DEVNULL) if smi else None
        try:
            with patch.object(Trainer, "run", measured_run), patch.object(sys, "argv", ["sm-train", *argv]):
                train.main()
        finally:
            if monitor:
                monitor.terminate()
                monitor.wait()
        memory_log.seek(0)
        memory_samples = []
        for line in memory_log:
            fields = [s.strip() for s in line.split(",")]
            if len(fields) == 2 and fields[0] == str(os.getpid()) and fields[1].isdigit():
                memory_samples.append(int(fields[1]))
    windows = make_windows(points, report["num_envs"])
    keys = ("training_transitions_per_second", "sampling_transitions_per_second", "updates_per_second")
    report.update(windows=windows, medians={k: statistics.median(w[k] for w in windows) for k in keys},
                  raw_update_points=points, native_online_error_iterations=online,
                  torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  process_peak_sampled_mib=max(memory_samples, default=None), process_memory_sample_count=len(memory_samples),
                  process_memory_sample_period_ms=500)
    with (output / "training-throughput.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["medians"]), flush=True)


if __name__ == "__main__":
    main()
