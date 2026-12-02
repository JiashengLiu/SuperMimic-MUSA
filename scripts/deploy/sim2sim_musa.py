"""在 CPU MuJoCo 中运行一次 G2 ground 闭环，策略在指定的 PyTorch 设备计算。"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

import sim2sim
from supermimic.deploy.torch_policy import TorchPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--artifacts", type=Path, default=sim2sim.ART, help="已解包的 deploy_artifacts 目录")
    parser.add_argument("--ckpt", default="e24_0355000", help="部署包名称，用于读取关节配置及可选的 ONNX 对照")
    parser.add_argument("--checkpoint", type=Path, help="策略检查点，默认使用部署包同名权重")
    parser.add_argument("--clip", default="shanshen_duosuomao_lean35kfs_pad2")
    parser.add_argument("--check-onnx", action="store_true", help="逐帧使用相同输入和 ONNX CPU 对照，最大绝对误差须小于 1e-4")
    args = parser.parse_args()
    sim2sim.ART = args.artifacts
    # v1.1 e24 的 G2 ground 条件，腰部约束通过上游模型构建函数读取。
    os.environ[sim2sim.WAIST_COUPLING_ENV] = "1.4,0.95"
    os.environ[sim2sim.WAIST_ROLL_ENV] = "range=0.72,damping=1.8"
    options = dict(sim2sim.PROFILES["ground"], ckpt=args.ckpt, clip=args.clip, lat=0,
                   kps=1.0, mass=0.0, fric=1.0, imu_model=True, vel_check_1khz=False)

    checkpoint = args.checkpoint or args.artifacts / "ckpts" / f"{args.ckpt}.pt"
    policy = TorchPolicy(checkpoint, args.device)
    reference = sim2sim.load_policy(args.ckpt) if args.check_onnx else None
    max_error = 0.0

    def predict(obs, goal):
        nonlocal max_error
        action = policy(obs, goal)
        if not np.isfinite(action).all():
            raise FloatingPointError("策略输出含有非有限值")
        if reference is not None:
            delta = np.abs(action - reference(obs, goal))
            if not np.isfinite(delta).all():
                raise FloatingPointError("ONNX 对照误差含有非有限值")
            max_error = max(max_error, float(delta.max()))
        return action

    row = sim2sim.g2_run(options, policy=predict)
    result = {k: row[k] for k in ("ckpt", "clip", "steps", "frames", "completed", "fall",
                                  "n_abort_steps", "track_rmse", "max_tilt_err_deg")}
    result.update(checkpoint=checkpoint.name, device=str(policy.device), profile="ground", latency_ms=0,
                  friction=1.0, kp_scale=1.0, extra_mass_kg=0.0)
    if reference is not None:
        result["onnx_max_abs_action_error"] = max_error
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if reference is not None and max_error >= 1e-4:
        raise SystemExit("同输入 ONNX CPU 对照超过上游导出误差界限 1e-4")
    if not row["completed"] or row["fall"] or row["n_abort_steps"]:
        raise SystemExit("该次 G2 ground 未通过")


if __name__ == "__main__":
    main()
