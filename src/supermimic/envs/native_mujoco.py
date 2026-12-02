"""原生 CPU MuJoCo 物理采样，运动库、回放、奖励和策略观测位于学习设备上。"""

from __future__ import annotations

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import torch

from supermimic.data.motion_convert import G1_JOINT_NAMES, headless_g1_xml
from supermimic.data.replay_buffer import ReplayBuffer
from supermimic.deploy.core import DeployConfig
from supermimic.envs.imu_model import imu_gravity_step, imu_observation
from supermimic.envs.mdp.motion_library import MotionLibrary
from supermimic.envs.mdp.reset_states import apply_fail_resets, load_fail_points, load_real_reset_states, quat_from_euler_xyz, sample_real_states
from supermimic.envs.mdp.return_sampler import ReturnBins, ReturnSamplerCfg
from supermimic.envs.mdp.rewards import TrackingRewardCfg
from supermimic.envs.tracking_bodies import ANCHOR_BODY, ROOT_BODY, TRACKED_BODIES
from supermimic.imagination.rollout import OBS_NOISE_HALF
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.kinematics.rotations import projected_gravity, quat_apply, quat_apply_inverse, quat_mul
from supermimic.world_model.heads import AnalyticHeads, analytic_observation, flatten_history_term_major
from supermimic.world_model.wm_trainer import reference_at


def _training_model(xml_path, cfg, export, training_env_cfg=None):
    """从固定版本 mjlab 的裸 G1 MJCF 和训练器导出的执行器参数构造平地场景。"""
    root = headless_g1_xml(xml_path)
    world = root.find("worldbody")
    for g in world.iter("geom"):
        if g.get("name", "").endswith("_collision"):
            foot = "_foot" in g.get("name")
            g.set("condim", "3" if foot else "1")
            if foot:
                g.set("priority", "1")
                g.set("friction", "0.6 0.005 0.0001")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.05")
    ET.SubElement(root, "option", timestep=str(export["sim_dt"]), integrator="implicitfast",
                  iterations="10", ls_iterations="20", tolerance="1e-8", ls_tolerance="0.01")
    actuators = ET.SubElement(root, "actuator")
    names = tuple(j.get("name") for j in world.iter("joint"))
    if names != G1_JOINT_NAMES or tuple(cfg.joint_names) != names:
        raise ValueError("G1 XML、部署参数与运动数据的 29 关节顺序必须一致")
    for i, joint in enumerate(world.iter("joint")):
        joint.set("armature", str(export["armature"][i]))
        joint.set("range", f"{cfg.joint_lower[i]} {cfg.joint_upper[i]}")
        ET.SubElement(actuators, "position", joint=names[i], name=names[i], kp=str(cfg.kp[i]),
                      kv=str(cfg.kd[i]), forcerange=f"{-cfg.effort_limit[i]} {cfg.effort_limit[i]}")
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    if training_env_cfg is not None:
        from supermimic.deploy.waist_coupling import add_waist_coupling
        from supermimic.deploy.waist_roll import set_waist_roll_range

        if training_env_cfg.waist_coupling:
            add_waist_coupling(spec, training_env_cfg.waist_coupling_k, training_env_cfg.waist_coupling_c)
        if training_env_cfg.waist_roll_range is not None:
            set_waist_roll_range(spec, training_env_cfg.waist_roll_range)
    return spec.compile()


class NativeMujocoEnv:
    """29 自由度平地 G1；各环境从运动库均匀抽取非末帧重置，固定物理参数。"""

    def __init__(self, xml_path, deploy_config, npz_files, *, num_envs, replay_capacity, device,
                 history=10, future_frames=10, action_noise_std=0.1, obs_noise=True, training_env_cfg=None):
        if min(num_envs, replay_capacity, history, future_frames) <= 0 or action_noise_std < 0:
            raise ValueError("环境数、回放容量和帧数必须为正，动作噪声标准差须非负")
        cfg = DeployConfig.load(deploy_config)
        export = json.loads(Path(deploy_config).read_text())
        self.decimation = int(export["decimation"])
        if not np.isclose(export["sim_dt"] * self.decimation, 0.02) or not np.isclose(cfg.control_dt, 0.02):
            raise ValueError("此跟踪任务需要 50 Hz 的控制周期")
        self.training_env_cfg = training_env_cfg
        self.control_dt = cfg.control_dt
        self.max_episode_steps = 500
        if training_env_cfg is not None:
            action_noise_std = training_env_cfg.action_noise_std
            obs_noise = training_env_cfg.obs_noise
            self.max_episode_steps = round(training_env_cfg.episode_length_s / cfg.control_dt)
        self.imu_enabled = training_env_cfg is not None and training_env_cfg.imu_sat_prob > 0
        self.fk_model = _training_model(xml_path, cfg, export, training_env_cfg)
        self.device = torch.device(device)
        self.num_envs = num_envs
        self.dr = None
        if training_env_cfg is not None and training_env_cfg.domain_randomization:
            from supermimic.envs.e24_randomization import E24Randomization

            self.dr = E24Randomization(training_env_cfg, self.fk_model, num_envs, self.device)
        self._init_physics()
        self.future_frames = future_frames
        self.action_noise_std = action_noise_std
        self.noise_half = OBS_NOISE_HALF.to(device) if obs_noise else None
        self.soft_limits = torch.tensor(np.stack([cfg.soft_lower, cfg.soft_upper], axis=-1),
                                        dtype=torch.float32, device=device)
        self.scale = torch.tensor(cfg.action_scale, dtype=torch.float32, device=device)
        for clip in npz_files:
            with np.load(clip) as motion:
                if motion["joint_pos"].shape[0] < 2:
                    raise ValueError(f"{clip} 至少需要两帧")
                if not np.isclose(np.asarray(motion["fps"]).item(), 50):
                    raise ValueError(f"{clip} 需要 50 Hz 训练 NPZ")
                if tuple(motion["joint_names"].astype(str)) != G1_JOINT_NAMES:
                    raise ValueError(f"{clip} 关节顺序与 G1 XML 不同")
        fk = G1Kinematics(self.fk_model, device=device)
        self.lib = MotionLibrary(npz_files, TRACKED_BODIES, cfg.default_joint_pos, device=device, fk=fk,
                                 compact=bool(training_env_cfg and training_env_cfg.compact_library))
        self.return_bins = None
        self.fail_frames = self.real_states = None
        self.real_ep = torch.zeros(num_envs, dtype=torch.bool, device=device)
        reward_cfg, pd = None, None
        if training_env_cfg is not None:
            ec = training_env_cfg
            if ec.sampling_mode == "return":
                bins_cfg = ReturnSamplerCfg(gmax_mode=ec.sampler_gmax_mode, softmax_temp=ec.sampler_softmax_temp,
                                            ema_alpha=ec.sampler_ema_alpha, count_warmstart=ec.sampler_count_warmstart,
                                            hard_clip_cap=ec.sampler_hard_clip_cap)
                self.return_bins = ReturnBins(bins_cfg, self.lib, num_envs, self.device, self.max_episode_steps + 2)
            if ec.real_reset_prob > 0:
                self.real_states = load_real_reset_states(ec.real_reset_file, self.lib, device)
                self.hard_limits = torch.as_tensor(self.fk_model.jnt_range[1:], device=device, dtype=torch.float32)
            if ec.fail_reset_frac > 0:
                fail_points = load_fail_points(ec.fail_reset_list)
                indices = {c.name:i for i, c in enumerate(self.lib.clips)}
                fail = [min(self.lib.clips[indices[n]].start + t - 1, self.lib.clips[indices[n]].end - 1)
                        for n, t in fail_points if n in indices]
                if not fail:
                    raise ValueError(f"失败帧文件与动作名称不匹配：{ec.fail_reset_list}")
                self.fail_frames = torch.tensor(fail, dtype=torch.long, device=device)
            if ec.waist_roll_model_soft_limits and ec.waist_roll_range is not None:
                from supermimic.deploy.waist_roll import soft_limits
                self.soft_limits[G1_JOINT_NAMES.index("waist_roll_joint")] = torch.tensor(
                    soft_limits(ec.waist_roll_range), device=device)
            reward_cfg = TrackingRewardCfg(
                w_tilt_hinge=ec.tilt_hinge_weight, tilt_hinge_knee=ec.tilt_hinge_knee,
                w_joint_torque=ec.joint_torque_weight, w_joint_vel_hinge=ec.joint_vel_hinge_weight,
                joint_vel_hinge_ids=tuple(G1_JOINT_NAMES.index(n) for n in ec.joint_vel_hinge_joints),
                joint_vel_hinge_thr=ec.joint_vel_hinge_thr,
                w_yaw_rate_hinge=ec.yaw_rate_hinge_weight, yaw_rate_hinge_thr=ec.yaw_rate_hinge_thr)
            weights = dict(ec.joint_torque_jw)
            values = dict(kp=cfg.kp, kd=cfg.kd, effort=cfg.effort_limit, scale=cfg.action_scale,
                          q0=cfg.default_joint_pos, jw=[weights.get(n, ec.joint_torque_jw_default) for n in G1_JOINT_NAMES])
            pd = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in values.items()}
        self.heads = AnalyticHeads(fk, TRACKED_BODIES, ANCHOR_BODY,
                                   ROOT_BODY, self.soft_limits, self.lib.default_joint_pos, reward_cfg, pd=pd)
        self.buffer = ReplayBuffer(num_envs, replay_capacity, 71, 29, 33, device)
        self.ids = torch.arange(num_envs, device=device)
        self.frame = torch.zeros_like(self.ids)
        self.clip_end = torch.zeros_like(self.ids, dtype=torch.bool)
        candidates = torch.arange(self.lib.num_frames, device=device)
        self.start_frames = candidates[candidates < self.lib.last_frame_of(candidates)]
        self.age = torch.zeros_like(self.ids)
        self.ep_start = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.state = torch.empty(num_envs, 71, device=device)
        self.prev_action = torch.zeros(num_envs, 29, device=device)
        self.xi = torch.zeros(num_envs, 33, device=device)
        self.xi[:, 0] = 0.6
        self.hist = torch.empty(history, num_envs, 93, device=device)
        if self.imu_enabled:
            self.imu_gravity = torch.zeros(num_envs, 3, device=device)
            self.imu_k = torch.zeros(num_envs, device=device)
            self.imu_active = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def _update_imu(self, quat, angular_velocity):
        self.imu_gravity = imu_gravity_step(self.imu_gravity, angular_velocity, projected_gravity(quat), self.imu_k,
                                            self.training_env_cfg.imu_gyro_limit, self.fk_model.opt.timestep)


    def _init_physics(self):
        self.models = self.dr.bind_cpu() if self.dr is not None else [self.fk_model] * self.num_envs
        self.data = [mujoco.MjData(model) for model in self.models]

    def _set_states(self, ids, states):
        for env_id, state in zip(ids.tolist(), states.cpu().numpy()):
            model, data = self.models[env_id], self.data[env_id]
            mujoco.mj_resetData(model, data)
            data.qpos[:] = state[:36]
            data.qvel[:] = state[36:]
            mujoco.mj_forward(model, data)

    def _advance(self, targets):
        if self.dr is None:
            for data, target in zip(self.data, targets.cpu().numpy()):
                data.ctrl[:] = target
        else:
            self.dr.begin_step(targets, self.frame, self.lib)
            for data, force in zip(self.data, self.dr.wrench.cpu().numpy()):
                data.xfrc_applied[self.dr.pelvis_id] = force
        if self.dr is not None or self.imu_enabled:
            for substep in range(self.decimation):
                if self.dr is not None:
                    for data, target in zip(self.data, self.dr.control(substep).cpu().numpy()):
                        data.ctrl[:] = target
                for model, data in zip(self.models, self.data):
                    mujoco.mj_step(model, data)
                if self.imu_enabled:
                    quat = np.stack([d.qpos[3:7] for d in self.data])
                    omega = np.stack([d.qvel[3:6] for d in self.data])
                    self._update_imu(torch.as_tensor(quat, device=self.device, dtype=torch.float32),
                                     torch.as_tensor(omega, device=self.device, dtype=torch.float32))
        else:
            for model, data in zip(self.models, self.data):
                mujoco.mj_step(model, data, nstep=self.decimation)
        state_np = np.stack([np.concatenate([d.qpos, d.qvel]) for d in self.data])
        return torch.as_tensor(state_np, device=self.device, dtype=torch.float32)

    def _reset_ids(self, ids):
        ec = self.training_env_cfg
        if self.return_bins is not None:
            frame = self.return_bins._sample_frames_mixture(len(ids))
        else:
            sample = torch.randint(len(self.start_frames), (len(ids),), device=self.device)
            frame = self.start_frames[sample]
        if self.fail_frames is not None:
            frame = apply_fail_resets(frame, self.fail_frames, self.lib, ec.fail_reset_frac, ec.fail_reset_window_s, self.control_dt)
        qpos, qvel = self.lib.ref_qpos_qvel(frame)
        if ec is not None and ec.reset_noise:
            pose = (2 * torch.rand(len(ids), 6, device=self.device) - 1) * qpos.new_tensor([.05, .05, .01, .1, .1, .2])
            vel = (2 * torch.rand(len(ids), 6, device=self.device) - 1) * qpos.new_tensor([.5, .5, .2, .52, .52, .78])
            world_ang = quat_apply(qpos[:, 3:7], qvel[:, 3:6])
            qpos[:, :3] += pose[:, :3]
            qpos[:, 3:7] = quat_mul(quat_from_euler_xyz(*pose[:, 3:].unbind(-1)), qpos[:, 3:7])
            qvel[:, :3] += vel[:, :3]
            qvel[:, 3:6] = quat_apply_inverse(qpos[:, 3:7], world_ang + vel[:, 3:])
            qpos[:, 7:] += .2 * torch.rand_like(qpos[:, 7:]) - .1
        qpos[:, 7:] = qpos[:, 7:].clamp(self.soft_limits[:, 0], self.soft_limits[:, 1])
        if self.real_states is not None:
            use = torch.rand(len(ids), device=self.device) < ec.real_reset_prob
            self.real_ep[ids] = use
            rows = use.nonzero().flatten()
            if len(rows):
                st = sample_real_states(self.real_states, ec, len(rows), self.device)
                frame[rows] = st["frame"]
                qpos[rows, :3], qpos[rows, 3:7] = st["root_pos"], st["root_quat"]
                qpos[rows, 7:] = st["joint_pos"].clamp(self.hard_limits[:, 0], self.hard_limits[:, 1])
                qvel[rows, :3], qvel[rows, 6:] = st["root_lin_vel"], st["joint_vel"]
                qvel[rows, 3:6] = quat_apply_inverse(st["root_quat"], st["root_ang_vel"])
        states = torch.cat([qpos, qvel], dim=-1)
        if self.dr is not None:
            self.dr.reset(ids, self.xi)
        self._set_states(ids, states)
        self.state[ids] = states
        if self.imu_enabled:
            self.imu_active[ids] = torch.rand(len(ids), device=self.device) < self.training_env_cfg.imu_sat_prob
            self.imu_k[ids] = torch.rand(len(ids), device=self.device) * self.training_env_cfg.imu_accel_k_max
            self.imu_gravity[ids] = projected_gravity(states[:, 3:7])
        self.clip_end[ids] = False
        self.frame[ids] = frame + 1  # 在 k 帧重置后，第一条动作跟踪 k+1。
        self.prev_action[ids] = 0
        self.age[ids] = 0
        self.ep_start[ids] = True

    def _observation(self):
        obs = analytic_observation(self.state, self.prev_action, self.xi, self.lib.default_joint_pos)
        if self.imu_enabled:
            obs = imu_observation(obs, self.imu_gravity, self.imu_active, self.training_env_cfg.imu_gyro_limit)
        if self.noise_half is not None:
            obs = obs + (torch.rand_like(obs) * 2 - 1) * self.noise_half
        self.hist = torch.cat([self.hist[1:], obs.unsqueeze(0)])
        self.hist = torch.where(self.ep_start[None, :, None], obs[None], self.hist)
        return {"policy": flatten_history_term_major(self.hist),
                "goal": self.lib.goal_window(self.frame, self.future_frames)}

    @torch.no_grad()
    def reset(self):
        # 显式中断也要切断旧 episode，防止回放采样跨越重置。
        if self.buffer.total_rows:
            self.buffer.end_episode(self.ids)
            if self.return_bins is not None:
                self.return_bins.ep_len.zero_()
        self._reset_ids(self.ids)
        return self._observation()

    @torch.no_grad()
    def step(self, action):
        executed = action
        if self.action_noise_std:
            executed = action + torch.randn_like(action) * self.action_noise_std
        state = self._advance(self.lib.default_joint_pos + executed * self.scale)
        ref = reference_at(self.lib, self.frame)
        terms = self.heads.reward(state, action, self.prev_action, ref)
        # 与 e24 采样器相同，力矩和膝速仅用于想象展开中的策略优化。
        reward = terms["total"] - terms["joint_torque"] - terms["joint_vel_hinge"]
        terminated = self.heads.terminated(state, ref)
        self.age += 1
        at_last = self.frame == self.lib.last_frame_of(self.frame)
        # 上游在最后目标帧首次被推进后标记 clip_end，下一次控制步再超时。
        clip_end = self.clip_end if self.training_env_cfg is not None else at_last
        done = terminated | clip_end | (self.age >= self.max_episode_steps)
        if self.return_bins is not None:
            self.return_bins.record_rewards(self.ids, reward, self.frame)
            finished = (done & ~self.real_ep).nonzero().flatten()
            if len(finished):
                self.return_bins.update_returns(finished, terminated[finished], clip_end[finished])
            self.return_bins.ep_len[done] = 0
        clip = self.lib.frame_clip[self.frame]
        self.buffer.add(self.ids, self.state, action, executed, self.xi, reward, terminated.float(),
                        self.frame, clip, torch.zeros_like(done), self.ep_start)
        self.state = state
        self.prev_action = action.clone()
        self.ep_start.fill_(False)
        ids = done.nonzero().flatten()
        if ids.numel():
            zeros = torch.zeros_like(action[ids])
            self.buffer.add(ids, state[ids], zeros, zeros, self.xi[ids], torch.zeros_like(reward[ids]),
                            terminated[ids].float(), self.frame[ids], clip[ids], torch.ones_like(done[ids]),
                            torch.zeros_like(done[ids]))
            self.buffer.end_episode(ids)
        if self.training_env_cfg is not None:
            self.frame = torch.minimum(self.frame + 1, self.lib.last_frame_of(self.frame))
            self.clip_end = at_last
        else:
            self.frame += 1
        if ids.numel():
            self._reset_ids(ids)
        return reward, done, self._observation()
