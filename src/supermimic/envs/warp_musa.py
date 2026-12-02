"""摩尔线程 MuJoCo Warp 3.6 的并行 G1 物理采样。"""

import os
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from supermimic.envs.native_mujoco import NativeMujocoEnv


class WarpMusaEnv(NativeMujocoEnv):
    def _init_physics(self):
        # mp_22 实测需要关闭厂商可选编译插件。插件选择未进入 Warp 缓存键。
        os.environ["WARP_MUSA_OPTIMIZER_PLUGIN"] = "0"
        base = Path(os.environ.get("WARP_CACHE_PATH", Path.home() / ".cache" / "warp"))
        wp.config.kernel_cache_dir = str(base / "supermimic-warp112-mjw36-no-plugin")
        wp.init()
        self.stream = wp.stream_from_torch(torch.musa.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.model = mjw.put_model(self.fk_model)
            self.model.opt.graph_conditional = False
            self.model.opt.ls_parallel = False
            self.data = mjw.put_data(self.fk_model, mujoco.MjData(self.fk_model),
                                     nworld=self.num_envs, nconmax=128, njmax=384)
            # 三个视图直接指向引擎的 MUSA 显存，物理与 Torch 共享同一个执行流。
            self.qpos = wp.to_torch(self.data.qpos)
            self.qvel = wp.to_torch(self.data.qvel)
            self.ctrl = wp.to_torch(self.data.ctrl)
            if self.dr is not None:
                self.dr.bind_warp(self.model, self.data)
        self.mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.mask_wp = wp.from_torch(self.mask, dtype=wp.bool)

    def _set_states(self, ids, states):
        with wp.ScopedStream(self.stream):
            self.mask.zero_()
            self.mask[ids] = True
            mjw.reset_data(self.model, self.data, self.mask_wp)
            self.qpos[ids] = states[:, :36]
            self.qvel[ids] = states[:, 36:]
            mjw.forward(self.model, self.data)

    def _advance(self, targets):
        with wp.ScopedStream(self.stream):
            if self.dr is None:
                self.ctrl.copy_(targets)
            else:
                self.dr.begin_step(targets, self.frame, self.lib)
                self.dr.apply_warp_wrench()
            for substep in range(self.decimation):
                if self.dr is not None:
                    self.ctrl.copy_(self.dr.control(substep))
                mjw.step(self.model, self.data)
                if self.imu_enabled:
                    self._update_imu(self.qpos[:, 3:7], self.qvel[:, 3:6])
            return torch.cat([self.qpos, self.qvel], dim=-1)
