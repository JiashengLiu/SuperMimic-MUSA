"""在 HybridRobotics/supermimic 的原生 Python 环境中评测外部 e24 策略。

使用作者注册的 GenCoord G1、CPU Warp 物理以及原生奖励和终止项。本入口覆盖
NJU v1.1 闪身步一条动作。源码和评测条件见 docs/MUSA.md。
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mjlab.tasks  # noqa: F401 - 注册基础 G1 环境
import mujoco
import numpy as np
import torch
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import supermimic.tasks  # noqa: F401 - 注册作者的 SuperMimic 任务

TASK = "SuperMimic-GenCoord-G1"
CLIP = "shanshen_duosuomao_lean35kfs_pad2"


def load_deploy_core():
    # 两个项目都叫 supermimic。仅单独加载外部策略的 NumPy 观测代码。
    path = Path(__file__).resolve().parents[2] / "src/supermimic/deploy/core.py"
    spec = importlib.util.spec_from_file_location("nju_deploy_core", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def prepare_motion(assets, output):
    model = mujoco.MjModel.from_xml_path(str(G1_XML))
    names = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    source = assets / "data/npz/lean35kfs_only" / f"{CLIP}.npz"
    goal_file = assets / "deploy_artifacts/clips" / f"{CLIP}.npz"
    with np.load(source) as motion, np.load(goal_file) as goal:
        source_names = motion["joint_names"].tolist()
        np.testing.assert_array_equal(source_names, goal["joint_names"])
        order = [source_names.index(name) for name in names]
        root = motion["body_names"].tolist().index("pelvis")
        arrays = {}
        for key in ("joint_pos", "joint_vel"):
            np.testing.assert_array_equal(motion[key], goal[key])
            arrays[key] = motion[key][:, order]
        for key in ("pos", "quat", "lin_vel", "ang_vel"):
            arrays[f"root_{key}_w"] = motion[f"body_{key}_w"][:, root]
        np.testing.assert_array_equal(arrays["root_pos_w"], goal["root_pos"])
        np.testing.assert_array_equal(arrays["root_quat_w"], goal["root_quat_wxyz"])
        np.savez(output, **arrays, fps=motion["fps"], joint_names=names)


def make_env(motion):
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = 1
    cfg.auto_reset = False  # 保留终止步的状态，遇到首次 done 即结束。
    cfg.seed = 42
    cfg.events = {"foot_friction": cfg.events["foot_friction"]}
    cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
    for group in cfg.observations.values():
        group.enable_corruption = False
    command = cfg.commands["motion"]
    command.motion_file = str(motion)
    command.joint_position_range = (0.0, 0.0)
    assert command.sampling_mode == "start" and not command.pose_range and not command.velocity_range
    return ManagerBasedRlEnv(cfg, device="cpu")


def actuator_check(env, cfg, action, order):
    model = env.sim.mj_model
    by_name = {model.joint(j).name.split("/")[-1]: i for i, j in enumerate(model.actuator_trnid[:, 0])}
    actuator_ids = [by_name[name] for name in cfg.joint_names]
    checks = {
        "kp": (model.actuator_gainprm[actuator_ids, 0], cfg.kp),
        "kd": (-model.actuator_biasprm[actuator_ids, 2], cfg.kd),
        "effort": (model.actuator_forcerange[actuator_ids, 1], cfg.effort_limit),
        "scale": (action.scale.numpy(), cfg.action_scale[order]),
        "offset": (action.offset.numpy(), cfg.default_joint_pos[order]),
    }
    differences = {}
    for name, (actual, expected) in checks.items():
        actual = np.asarray(actual).reshape(-1)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6, err_msg=name)
        differences[f"{name}_max_abs_diff"] = float(np.max(np.abs(actual - expected)))
    return differences


def rollout(env, module, cfg, clip, filename, max_step_reward, trajectory_file):
    actor = torch.jit.load(str(filename), map_location="cpu").eval()

    @torch.inference_mode()
    def policy(obs, goal):
        inputs = [torch.tensor(x, dtype=torch.float32).unsqueeze(0) for x in (obs, goal)]
        values = actor(*inputs)[0].numpy()
        if values.shape != (29,) or not np.isfinite(values).all():
            raise ValueError("策略应返回 29 个有限动作分量")
        return values

    command = env.command_manager.get_term("motion")
    robot = env.scene["robot"]
    action = env.action_manager.get_term("joint_pos")
    sensors = [robot.joint_names.index(name) for name in cfg.joint_names]
    order = [cfg.joint_names.index(name) for name in action.target_names]
    scale, offset = action.scale.numpy()[0], action.offset.numpy()[0]
    bridge = module.DeployCore(cfg, policy, clip)
    env.reset(seed=42)

    qpos_indices = torch.cat((robot.indexing.free_joint_q_adr, robot.indexing.joint_q_adr[sensors]))

    def current_pose():
        return env.sim.data.qpos[0, qpos_indices].numpy()

    poses = [current_pose()] if trajectory_file is not None else []
    initial_pos = robot.data.root_link_pos_w[0].tolist()
    horizon = clip.num_frames - 1
    rewards = []
    terminal_z = {}

    # 原生判据在每个控制步最后一次 forward() 之前触发，在其采样点读高度。
    compute = env.termination_manager.compute

    def record_height():
        done = compute()
        # 片尾的 MotionCommand 会在 step() 返回前把机器人移回第 0 帧。
        # 在命令刷新前读取当前控制步真正积分得到的广义坐标。
        if trajectory_file is not None:
            poses.append(current_pose())
        if bool(done[0]):
            ref = float(command.anchor_pos_w[0, 2])
            actual = float(command.robot_anchor_pos_w[0, 2])
            terminal_z.update(reference_m=ref, actual_m=actual, abs_error_m=abs(ref - actual))
        return done

    with patch.object(env.termination_manager, "compute", record_height):
        for frame in range(1, horizon + 1):
            assert int(command.time_steps[0]) == frame and bridge.frame == frame - 1
            state = robot.data
            obs = bridge.observation(
                state.joint_pos[0, sensors].numpy(),
                state.joint_vel[0, sensors].numpy(),
                state.root_link_ang_vel_b[0].numpy(),
                state.root_link_quat_w[0].numpy(),
            )
            raw = policy(obs, bridge.goal())
            target = cfg.default_joint_pos + cfg.action_scale * raw
            native_action = (target[order] - offset) / scale
            bridge.last_action, bridge.frame = raw.copy(), frame
            _, reward, terminated, timed_out, _ = env.step(torch.tensor(native_action, dtype=torch.float32)[None])
            rewards.append(float(reward[0]))
            if bool(terminated[0]) or bool(timed_out[0]):
                break
    reasons = [
        key for key in env.termination_manager.active_terms if bool(env.termination_manager.get_term(key)[0])
    ]
    if not reasons:
        raise RuntimeError("评测已耗尽动作帧，但原生环境未返回终止标记")
    success = bool(timed_out[0]) and not bool(terminated[0]) and "motion_end" in reasons
    if trajectory_file is not None:
        with trajectory_file.open("xb") as stream:
            np.savez_compressed(
                stream,
                frames=np.arange(len(poses)),
                qpos=np.stack(poses),
                joint_names=cfg.joint_names,
                fps=1 / env.step_dt,
                terminal_frame=frame,
                success=success,
            )
    total = sum(rewards)
    return dict(
        steps=len(rewards),
        planned_steps=horizon,
        initial_pelvis_xyz=initial_pos,
        success=success,
        terminated=bool(terminated[0]),
        timed_out=bool(timed_out[0]),
        termination_reasons=reasons,
        sum_reward=total,
        normalized_return=total / (max_step_reward * horizon),
        normalized_return_per_executed_step=total / (max_step_reward * len(rewards)),
        terminal_pelvis_z=terminal_z,
        final_target_frame=frame,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="NJU v1.1 发布资产的解压目录")
    parser.add_argument("--out", type=Path, required=True, help="新建的 JSON 结果文件")
    parser.add_argument("--policy", nargs=2, action="append", required=True, metavar=("NAME", "JIT"))
    parser.add_argument("--trajectory-dir", type=Path, help="按模型名另存原生闭环的逐帧姿态")
    args = parser.parse_args()
    if args.out.exists() or len({name for name, _ in args.policy}) != len(args.policy):
        parser.error("请指定新的输出文件，并为每份策略使用不同名称")
    if args.trajectory_dir is not None:
        args.trajectory_dir.mkdir(parents=True, exist_ok=True)
        for name, _ in args.policy:
            if not name or Path(name).name != name or (args.trajectory_dir / f"{name}.npz").exists():
                parser.error("策略名称须可用作新轨迹文件名")
    torch.set_num_threads(1)
    module = load_deploy_core()
    art = args.assets / "deploy_artifacts"
    cfg = module.DeployConfig.load(art / "e24_0355000/deploy_config.json")
    clip = module.Clip.load(art / "clips" / f"{CLIP}.npz")
    with TemporaryDirectory() as work:
        motion = Path(work) / f"{CLIP}.npz"
        prepare_motion(args.assets, motion)
        env = make_env(motion)
        try:
            action = env.action_manager.get_term("joint_pos")
            order = [cfg.joint_names.index(name) for name in action.target_names]
            checks = actuator_check(env, cfg, action, order)
            weights = {name: term.weight for name, term in env.cfg.rewards.items()}
            max_reward = env.step_dt * sum(max(w, 0.0) for w in weights.values())
            assert np.isclose(max_reward, 0.1) and np.isclose(env.step_dt, cfg.control_dt)
            results = dict(
                task=TASK,
                clip=CLIP,
                simulator="HybridRobotics mjlab_research CPU Warp",
                steps_per_full_motion=clip.num_frames - 1,
                control_hz=1 / env.step_dt,
                physics_hz=1 / env.physics_dt,
                actuators=checks,
                max_step_reward=max_reward,
                reward_weights=weights,
                cases={},
            )
            for name, filename in args.policy:
                trajectory = args.trajectory_dir / f"{name}.npz" if args.trajectory_dir is not None else None
                row = rollout(env, module, cfg, clip, filename, max_reward, trajectory)
                results["cases"][name] = row
                print(
                    f"{name}: {row['steps']}/{row['planned_steps']}, "
                    f"{row['termination_reasons']}, return={row['normalized_return']:.6f}",
                    flush=True,
                )
        finally:
            env.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as out:
        json.dump(results, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
