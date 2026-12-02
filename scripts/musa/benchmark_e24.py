"""在单张 CUDA 或 MUSA 卡上计时 NJU e24 的策略和世界模型动力学网络。"""

import argparse
import hashlib
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path, PosixPath

import numpy as np
import torch

from supermimic.policy.nets import Policy, PolicyCfg
from supermimic.world_model.dynamics import DynamicsMLP


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def measure(operation, synchronize, warmup, steps, repeats):
    for _ in range(warmup):
        operation()
    synchronize()
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(steps):
            operation()
            synchronize()
        seconds.append(time.perf_counter() - start)
    return seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", required=True, help="cuda:N 或 musa:N")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 256, 4096])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(*args.batch_sizes, args.warmup, args.steps, args.repeats) <= 0:
        parser.error("批量、预热、步数和重复次数须大于零")
    if args.output.exists():
        parser.error(f"输出已存在，请指定新文件：{args.output}")

    backend_name = args.device.split(":")[0]
    if backend_name == "musa":
        import torch_musa

        matmul = torch.musa.matmul
        torch.backends.mudnn.allow_tf32 = False
        runtime = torch_musa.__version__
    elif backend_name == "cuda":
        matmul = torch.backends.cuda.matmul
        runtime = torch.version.cuda
    else:
        parser.error("--device 需要 cuda:N 或 musa:N")
    backend = getattr(torch, backend_name)
    device = torch.device(args.device)
    backend.set_device(device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    matmul.allow_tf32 = False
    checkpoint_hash = sha256(args.checkpoint)
    if checkpoint_hash != "657222939a463a0e7889ee9130cc17a4962640f038a13724fbe6322fced4824d":
        parser.error("检查点 SHA-256 与 NJU v1.1 发布的 e24 不符")
    with torch.serialization.safe_globals([PosixPath]):
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    actor = Policy(PolicyCfg(**ck["config"]["policy"])).eval()
    actor.load_state_dict(ck["policy"])
    dynamics = DynamicsMLP(hidden=ck["config"]["world_model"]["hidden"]).eval()
    dynamics.load_state_dict({k.removeprefix("dynamics."): v for k, v in ck["wm"].items()
                              if k.startswith("dynamics.")})
    del ck
    report = dict(utc=datetime.now(timezone.utc).isoformat(), device=str(device),
                  gpu=backend.get_device_name(device), torch=torch.__version__, runtime=runtime,
                  numpy=np.__version__, python=platform.python_version(), checkpoint_sha256=checkpoint_hash,
                  script_sha256=sha256(Path(__file__)), dtype="float32", matmul_tf32=matmul.allow_tf32,
                  seed=42, warmup=args.warmup, steps=args.steps, repeats=args.repeats,
                  timing="wall time with device synchronization after every forward; inputs resident on GPU",
                  results=[])
    with torch.inference_mode():
        for name, model, widths in (("actor", actor, (930, 680)), ("dynamics_mlp", dynamics, (71, 29, 33))):
            for batch in args.batch_sizes:
                rng = np.random.Generator(np.random.PCG64(42))
                arrays = [rng.standard_normal((batch, n), dtype=np.float32) for n in widths]
                input_hash = hashlib.sha256()
                for array in arrays:
                    input_hash.update(array.tobytes())
                cpu_inputs = [torch.from_numpy(a) for a in arrays]
                reference = model.cpu()(*[a[:8] for a in cpu_inputs])
                inputs = [a.to(device) for a in cpu_inputs]
                model.to(device)
                output = model(*inputs)[:8].cpu()
                torch.testing.assert_close(output, reference, rtol=1e-4, atol=1e-4)
                seconds = measure(lambda: model(*inputs), backend.synchronize,
                                  args.warmup, args.steps, args.repeats)
                median = statistics.median(seconds)
                row = dict(workload=name, batch=batch, input_sha256=input_hash.hexdigest(),
                           max_abs_error_vs_cpu=float((output - reference).abs().max()),
                           seconds=seconds, median_ms_per_call=median * 1000 / args.steps,
                           median_samples_per_second=batch * args.steps / median)
                report["results"].append(row)
                print(f"{name} batch={batch}: {row['median_ms_per_call']:.3f} ms, "
                      f"{row['median_samples_per_second']:.1f} samples/s", flush=True)
    with args.output.open("x") as output_file:
        json.dump(report, output_file, indent=2, allow_nan=False)
        output_file.write("\n")


if __name__ == "__main__":
    main()
