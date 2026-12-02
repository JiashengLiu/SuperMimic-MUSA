"""e24 的启动/回合域随机化、执行器延迟和按参考帧触发的骨盆扰动。"""

import copy
import re

import mujoco
import numpy as np
import torch


class E24Randomization:
    def __init__(self, cfg, model, num_envs, device):
        self.cfg, self.nominal, self.n, self.device = cfg, model, num_envs, device
        self.pelvis_id = model.body("pelvis").id
        self.torso = model.body("torso_link").id
        self.waist = int(model.joint("waist_roll_joint").dofadr[0])
        self.feet = [i for i in range(model.ngeom)
                     if re.fullmatch(r"(left|right)_foot[1-7]_collision", model.geom(i).name or "")]
        if len(self.feet) != 14:
            raise ValueError("e24 训练需要 G1 的 14 个足部碰撞几何体")
        self.com = (2 * torch.rand(num_envs, 3, device=device) - 1) * torch.tensor(
            [.025, .05, .05], device=device)
        self.delay = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.fresh = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.target = torch.zeros(num_envs, model.nu, device=device)
        self.bias = torch.zeros_like(self.target)
        self.wrench = torch.zeros(num_envs, 6, device=device)
        self.push_value = torch.zeros_like(self.wrench)
        self.push_on = torch.zeros_like(self.fresh)
        self.push_start = torch.zeros_like(self.delay)
        self.push_steps = torch.zeros_like(self.delay)
        self.push_scale = torch.tensor([*cfg.dr_push_force, *cfg.dr_push_torque], device=device)
        self.clip_ok = None
        self.models = None
        self.warp_fields = {}
        self.scratch = copy.copy(model)
        self.const_data = mujoco.MjData(self.scratch)
        self.fields = ["body_ipos", "geom_friction"]
        if cfg.dr_torso_mass_add is not None:
            self.fields.append("body_mass")
        if cfg.dr_kp_range is not None:
            self.fields += ["actuator_gainprm", "actuator_biasprm"]
        if cfg.dr_waist_roll_damping is not None:
            self.fields.append("dof_damping")
        if cfg.dr_waist_roll_friction is not None:
            self.fields.append("dof_frictionloss")
        if cfg.dr_knee_effort_scale is not None:
            self.fields.append("actuator_forcerange")
            self.knees = [model.actuator(n + "_knee_joint").id for n in ("left", "right")]
        # COM, mass change the qpos0 solver weights. Compute them with this collector's
        # exact MuJoCo model. Updating a shared nominal row would couple different worlds.
        for name in ("body_subtreemass", "dof_invweight0", "body_invweight0", "actuator_acc0",
                     "tendon_invweight0", "cam_poscom0", "light_poscom0"):
            if getattr(model, name).size:
                self.fields.append(name)

    def bind_cpu(self):
        self.models = [copy.copy(self.nominal) for _ in range(self.n)]
        return self.models

    def bind_warp(self, model, data):
        import warp as wp

        # Warp 3.6 reads a per-world meaninertia. Later versions remove that field.
        names = self.fields + (["meaninertia"] if hasattr(model, "stat") else [])
        for name in names:
            owner = model.stat if name == "meaninertia" else model
            field = getattr(owner, name)
            base = wp.to_torch(field)
            expanded = base.expand(self.n, *base.shape[1:]).clone().contiguous()
            setattr(owner, name, wp.from_torch(expanded, dtype=field.dtype))
            self.warp_fields[name] = expanded
        self.warp_wrench = wp.to_torch(data.xfrc_applied)

    def _sample(self, rows, cols, bounds):
        lo, hi = bounds
        return lo + (hi - lo) * torch.rand(rows, cols, device=self.device)

    def reset(self, ids, xi):
        """仅修改选中环境；质心偏移每个环境启动时抽取一次。"""
        if not len(ids):
            return
        count, cfg = len(ids), self.cfg
        xi[ids, 0] = self._sample(count, 1, (.3, 1.2)).flatten()
        self.bias[ids] = self._sample(count, self.nominal.nu, (-.01, .01))
        xi[ids, 1:30] = self.bias[ids]
        xi[ids, 30:33] = self.com[ids]
        self.fresh[ids] = True
        if cfg.dr_action_delay_substeps:
            self.delay[ids] = torch.randint(cfg.dr_action_delay_substeps + 1, (count,), device=self.device)
        self.wrench[ids] = 0
        if cfg.dr_push_prob > 0:
            self.push_on[ids] = torch.rand(count, device=self.device) < cfg.dr_push_prob
            a, b = cfg.dr_push_frames
            self.push_start[ids] = torch.randint(a, b + 1, (count,), device=self.device)
            a, b = cfg.dr_push_steps
            self.push_steps[ids] = torch.randint(a, b + 1, (count,), device=self.device)
            self.push_value[ids] = self._sample(count, 6, (-1, 1)) * self.push_scale

        friction, com = xi[ids, 0].cpu().numpy(), self.com[ids].cpu().numpy()
        kp = self._sample(count, self.nominal.nu, cfg.dr_kp_range).cpu().numpy() if cfg.dr_kp_range else None
        mass = self._sample(count, 1, cfg.dr_torso_mass_add).cpu().numpy() if cfg.dr_torso_mass_add else None
        damping = self._sample(count, 1, cfg.dr_waist_roll_damping).cpu().numpy() if cfg.dr_waist_roll_damping else None
        drag = self._sample(count, 1, cfg.dr_waist_roll_friction).cpu().numpy() if cfg.dr_waist_roll_friction else None
        knee = self._sample(count, 2, cfg.dr_knee_effort_scale).cpu().numpy() if cfg.dr_knee_effort_scale else None

        host_rows = {name: np.empty((count, *t.shape[1:]), dtype=np.float32)
                     for name, t in self.warp_fields.items()}
        for row, i in enumerate(ids.tolist()):
            m = self.scratch if self.models is None else self.models[i]
            m.geom_friction[self.feet, 0] = friction[row]
            m.body_ipos[self.torso] = self.nominal.body_ipos[self.torso] + com[row]
            if kp is not None:
                m.actuator_gainprm[:, 0] = self.nominal.actuator_gainprm[:, 0] * kp[row]
                m.actuator_biasprm[:, 1] = self.nominal.actuator_biasprm[:, 1] * kp[row]
            if mass is not None:
                m.body_mass[self.torso] = self.nominal.body_mass[self.torso] + mass[row, 0]
            if damping is not None:
                m.dof_damping[self.waist] = damping[row, 0]
            if drag is not None:
                m.dof_frictionloss[self.waist] = drag[row, 0]
            if knee is not None:
                m.actuator_forcerange[self.knees] = self.nominal.actuator_forcerange[self.knees] * knee[row, :, None]
            mujoco.mj_setConst(m, self.const_data)
            for name, dst in host_rows.items():
                dst[row] = m.stat.meaninertia if name == "meaninertia" else getattr(m, name)
        for name, values in host_rows.items():
            self.warp_fields[name][ids] = torch.as_tensor(values, device=self.device)

    def begin_step(self, targets, frame, library):
        """上游 step event 在物理结束后运行；按上一控制步的目标帧准备本步外力。"""
        self.previous = torch.where(self.fresh[:, None], targets, self.target)
        self.target = targets
        if self.cfg.dr_push_prob > 0:
            if self.clip_ok is None:
                matches = [not self.cfg.dr_push_clips or any(s in clip.name for s in self.cfg.dr_push_clips)
                           for clip in library.clips]
                if not any(matches):
                    raise ValueError(f"骨盆扰动没有匹配的动作 {self.cfg.dr_push_clips}")
                self.clip_ok = torch.tensor(matches, device=self.device)
            previous_frame = (frame - 1).clamp_min(0)
            clip = library.frame_clip[previous_frame]
            local = previous_frame - library.clip_start[clip]
            on = self.push_on & ~self.fresh & self.clip_ok[clip] & (local >= self.push_start) & (local < self.push_start + self.push_steps)
            self.wrench = self.push_value * on[:, None]
        self.fresh.fill_(False)

    def apply_warp_wrench(self):
        self.warp_wrench[:, self.pelvis_id] = self.wrench

    def control(self, substep):
        """编码器偏置同时作用于控制目标和观测，第一条新动作没有跨回合延迟。"""
        target = torch.where((substep < self.delay)[:, None], self.previous, self.target)
        return target - self.bias
