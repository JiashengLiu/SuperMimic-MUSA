"""在单张 MUSA 设备上训练 SuperMimic，物理采样可选原生 MuJoCo 或 Warp MUSA。"""

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict
from pathlib import Path, PosixPath

import torch


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", required=True, type=Path, help="mjlab 的独立 G1 模型 XML")
    parser.add_argument("--deploy-config", required=True, type=Path, help="上游导出的 deploy_config.json")
    parser.add_argument("--motion", required=True, nargs="+", type=Path, help="训练用动作 NPZ（含 body_names）")
    parser.add_argument("--output", required=True, type=Path, help="写入 ckpt_latest.pt 的目录")
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--resume", type=Path, help="从本入口保存的检查点恢复网络与优化器，重新采样回放")
    checkpoint.add_argument("--init-from", type=Path, help="用兼容的上游检查点初始化世界模型、策略和价值网络，开启新的训练")
    parser.add_argument("--checkpoint-training", action="store_true",
                        help="从上游 e24 继承学习器、优化器、调度、奖励、IMU 和腰部配置；环境采样差异见 docs/MUSA.md")
    parser.add_argument("--fail-reset-list", type=Path, help="覆盖检查点中记录的失败窗口 CSV 路径")
    parser.add_argument("--real-reset-file", type=Path, help="覆盖检查点中记录的实机状态 NPZ 路径")
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--physics", choices=["cpu", "warp-musa"], default="cpu", help="物理采样使用的后端")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--iterations", type=int, help="总采样步数，包含已恢复的步数")
    parser.add_argument("--warmup", type=int, help="每次启动后先采样的步数")
    parser.add_argument("--wm-window", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--replay-capacity", type=int, help="每个环境的回放容量")
    parser.add_argument("--checkpoint-every", type=int)
    return parser.parse_args()


def training_settings(args, ck):
    from supermimic.config import EnvCfg, ScheduleCfg
    from supermimic.imagination.policy_trainer import PolicyTrainerCfg
    from supermimic.world_model.wm_trainer import WMTrainerCfg

    inherited = args.checkpoint_training or (args.resume and ck.get("checkpoint_training", False))
    if inherited:
        if ck is None or "schedule" not in ck["config"]:
            raise ValueError("--checkpoint-training 需要带原始训练配方的 e24 检查点")
        cfg = ck["config"]
        # 新检查点只把原始环境设置当作来源记录，避免评测器误认为已实现全部采样机制。
        env_cfg = EnvCfg(**(cfg["source_environment"] if "source_environment" in cfg else cfg["env"]))
        if args.fail_reset_list is not None:
            env_cfg.fail_reset_list = args.fail_reset_list
        elif str(env_cfg.fail_reset_list) == "data/npz/lalaland_pad/reset_points_e23.csv" and not Path(env_cfg.fail_reset_list).exists():
            env_cfg.fail_reset_list = Path("motions/shanshen_duosuomao/reset_points_lean35kfs.csv")
        if args.real_reset_file is not None:
            env_cfg.real_reset_file = args.real_reset_file
        sched = ScheduleCfg(**cfg["schedule"])
        if sched.lr_constant is None:
            raise ValueError("此路径支持 e24 的恒定学习率调度")
        wt = WMTrainerCfg(**cfg["wm_trainer"])
        pt = PolicyTrainerCfg(**cfg["policy_trainer"])
        wt.compile = pt.compile = None
        if args.batch_size is not None:
            wt.batch_size = pt.batch_size = args.batch_size
        if args.wm_window is not None:
            wt.window = args.wm_window
        if args.horizon is not None:
            pt.horizon = args.horizon
        defaults = dict(seed=cfg.get("seed", 0), num_envs=env_cfg.num_envs,
                        replay_capacity=env_cfg.replay_capacity, warmup=sched.warmup_iterations,
                        checkpoint_every=sched.checkpoint_interval,
                        iterations=sched.total_iterations - ck.get("source_iteration", ck["iteration"]))
        if args.resume:
            defaults.update({k: ck["run_args"][k] for k in defaults if k in ck["run_args"]})
    else:
        if args.real_reset_file or args.fail_reset_list:
            raise ValueError("指定重置文件需要 --checkpoint-training")
        env_cfg = None
        sched = None
        wt = WMTrainerCfg(window=4 if args.wm_window is None else args.wm_window,
                          batch_size=32 if args.batch_size is None else args.batch_size, batches_per_update=1, compile=None)
        pt = PolicyTrainerCfg(horizon=4 if args.horizon is None else args.horizon, batch_size=wt.batch_size,
                              compile=None, critic_epochs=1, critic_minibatches=1)
        defaults = dict(seed=0, num_envs=4, replay_capacity=256, warmup=16, checkpoint_every=50, iterations=100)
    for name, default in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, default)
    if min(args.num_envs, args.iterations, wt.window, wt.batch_size, pt.batch_size, pt.horizon, args.checkpoint_every) < 1:
        raise ValueError("环境数、采样步数、窗口、批大小和检查点间隔必须为正数")
    if args.warmup < wt.window or args.replay_capacity < max(wt.window + 1, pt.history + 2):
        raise ValueError("预热步数和回放容量必须能容纳世界模型窗口及策略历史")
    if pt.batch_size * pt.horizon < pt.critic_minibatches:
        raise ValueError("每个 critic minibatch 至少需要一个样本")
    args.checkpoint_training = bool(inherited)
    return env_cfg, sched, wt, pt


def save_checkpoint(path, state):
    # Keep the previous checkpoint usable if a write fails or the process is interrupted.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            torch.save(state, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            Path(tmp.name).unlink(missing_ok=True)
            raise
    os.replace(tmp.name, path)


def main():
    args = arguments()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("该入口每个训练任务使用一张设备。")
    if args.device.split(":")[0] == "musa":
        import torch_musa  # noqa: F401  (registers the MUSA device)

        if not torch.musa.is_available():
            raise RuntimeError("当前 PyTorch 环境无法使用 MUSA。")
    device = torch.device(args.device)
    from supermimic.envs.native_mujoco import NativeMujocoEnv
    from supermimic.imagination.policy_trainer import PolicyTrainer
    from supermimic.policy.nets import Critic, CriticCfg, Policy, PolicyCfg
    from supermimic.world_model.wm_trainer import WorldModelTrainer
    from supermimic.world_model.world_model import WorldModel, WorldModelCfg

    ckpt_path = args.output / "ckpt_latest.pt"
    if ckpt_path.exists() and (args.resume is None or ckpt_path.resolve() != args.resume.resolve()):
        raise FileExistsError(f"{ckpt_path} 已存在，请使用 --resume 或新的输出目录。")
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.resume or args.init_from
    ck = None
    if source:
        # Upstream v1.1 serializes paths in the training configuration.
        with torch.serialization.safe_globals([PosixPath]):
            ck = torch.load(source, map_location="cpu", weights_only=True)
    if args.resume and ck.get("training_backend") not in ("native_mujoco", "warp_musa"):
        raise ValueError("--resume 需要此 MuJoCo 训练入口生成的检查点。")
    backend = "warp_musa" if args.physics == "warp-musa" else "native_mujoco"
    env_cfg, sched, wtcfg, ptcfg = training_settings(args, ck)
    start = ck["iteration"] if args.resume else 0
    updates = ck["num_updates"] if args.resume else 0
    if args.iterations <= start + args.warmup:
        raise ValueError(f"--iterations 必须大于已完成步数 {start} + --warmup {args.warmup}。")
    torch.manual_seed(args.seed + start)
    pcfg, ccfg, wcfg = PolicyCfg(), CriticCfg(), WorldModelCfg()
    if ck is not None:
        saved_cfg = ck["config"]
        for key, model_cfg in (("policy", pcfg), ("critic", ccfg), ("world_model", wcfg)):
            if saved_cfg.get(key) != asdict(model_cfg):
                raise ValueError(f"检查点 {key} 与 29 关节、930 维历史观测、680 维目标默认模型配置不兼容。")
        if ck.get("training_backend") not in ("native_mujoco", "warp_musa"):
            source_env = saved_cfg["env"]
            if source_env["lock_waist"] or source_env["anchor_obs"] or source_env["future_frames"] != 10:
                raise ValueError("需要活动腰部、10 帧目标、无额外锚点观测的检查点。")
    env_type = NativeMujocoEnv
    if args.physics == "warp-musa":
        if device.type != "musa":
            raise ValueError("warp-musa 物理后端需要 --device musa:N")
        from supermimic.envs.warp_musa import WarpMusaEnv

        env_type = WarpMusaEnv
    env = env_type(args.xml, args.deploy_config, args.motion, num_envs=args.num_envs,
                  replay_capacity=args.replay_capacity, device=device, training_env_cfg=env_cfg)
    wm = WorldModel(wcfg, env.heads, device)
    pi, critic = Policy(pcfg).to(device), Critic(ccfg, pcfg=pcfg).to(device)
    wt = WorldModelTrainer(wm, env.lib, wtcfg)
    pt = PolicyTrainer(wm, pi, critic, env.lib, ptcfg)
    modules = {"wm": wm, "policy": pi, "critic": critic,
               "wm_opt": wt.opt, "policy_opt": pt.opt, "critic_opt": pt.critic_opt}
    source_iteration = 0
    if ck is not None:
        source_iteration = ck.get("source_iteration", ck["iteration"])
        restore_optimizers = bool(args.resume or args.checkpoint_training)
        for key, module in modules.items():
            if restore_optimizers or key in ("wm", "policy", "critic"):
                module.load_state_dict(ck[key])
        print(f"checkpoint={source.name} source_iteration={ck['iteration']} load_optimizers={restore_optimizers}", flush=True)
        if env.return_bins is not None:
            env.return_bins.load_sampler_state(ck)
        del ck
    config = {"policy": asdict(pcfg), "critic": asdict(ccfg), "world_model": asdict(wcfg),
              "wm_trainer": asdict(wtcfg), "policy_trainer": asdict(ptcfg)}
    if sched is not None:
        wt.set_lr(sched.lr_constant)
        pt.set_lr(sched.lr_constant * ptcfg.lr / wtcfg.lr)
        source_env = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(env_cfg).items()}
        config.update(source_environment=source_env, schedule=asdict(sched), seed=args.seed)
        print(f"checkpoint_training wm_batch={wtcfg.batch_size} policy_batch={ptcfg.batch_size} "
              f"window={wtcfg.window} horizon={ptcfg.horizon} utd={sched.updates_per_env_step} "
              f"lr={wt.opt.param_groups[0]['lr']} direct_physics_dr={env.dr is not None} reset_sampling=return_bins+failure_window+real_log", flush=True)
    # Keep checkpoint metadata portable for weights_only=True loading.
    run_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_args["motion"] = [str(p) for p in args.motion]
    obs = env.reset()
    print(f"physics={args.physics} learner={next(pi.parameters()).device} start={start} updates={updates}", flush=True)
    update_credit = 0.0
    for it in range(start + 1, args.iterations + 1):
        with torch.no_grad():
            act = pi(obs["policy"], obs["goal"])
            reward, done, obs = env.step(act)
        if sched is not None and it - start >= args.warmup:
            update_credit += sched.updates_per_env_step
        elif sched is None and it - start > args.warmup:
            update_credit += 1.0
        while update_credit >= 1.0:
            update_credit -= 1.0
            wm_metrics = wt.update(env.buffer)
            for _ in range(sched.policy_updates_per_wm_update if sched is not None else 1):
                pi_metrics = pt.update(env.buffer)
            if not all(math.isfinite(v) for v in (*wm_metrics.values(), *pi_metrics.values())):
                raise FloatingPointError(f"第 {it} 步出现非有限训练指标。")
            updates += 1
            print(json.dumps({"iteration": it, "updates": updates, "device": str(act.device),
                              "wm_loss": wm_metrics["loss"], "wm_grad": wm_metrics["grad_norm"],
                              "actor_grad": pi_metrics["policy_grad_norm"], "critic_loss": pi_metrics["critic_loss"],
                              "step_reward": float(reward.mean()), "done_count": int(done.sum())}), flush=True)
        if it % args.checkpoint_every == 0 or it == args.iterations:
            save_checkpoint(ckpt_path, {"training_backend": backend, "iteration": it,
                                       "checkpoint_training": args.checkpoint_training, "source_iteration": source_iteration,
                                       "num_updates": updates, "config": config, "run_args": run_args,
                                       **(env.return_bins.sampler_state() if env.return_bins is not None else {}),
                                       **{k: m.state_dict() for k, m in modules.items()}})


if __name__ == "__main__":
    main()
