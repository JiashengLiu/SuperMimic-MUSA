"""用 v1.1 的真实检查点、动作和 87 条实机状态测试配方继承。"""
import os
from pathlib import Path, PosixPath
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.envs.native_mujoco import NativeMujocoEnv
from supermimic.scripts.train_musa import training_settings

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get("SUPERMIMIC_TEST_ASSETS", ROOT))
CKPT = ASSETS / "deploy_artifacts/ckpts/e24_0355000.pt"
CONFIG = ASSETS / "deploy_artifacts/e24_0355000/deploy_config.json"
MOTION = ASSETS / "data/npz/lean35kfs_only/shanshen_duosuomao_lean35kfs_pad2.npz"
REAL = ASSETS / "data/real_reset/lean35kfs_landing_real_e22e23.npz"
XML = ASSETS / "data/mjlab/g1.xml"


@pytest.mark.skipif(not all(p.is_file() for p in (CKPT, CONFIG, MOTION, XML, REAL)), reason="需要 v1.1 训练资产")
def test_e24_settings_reset_and_terminal_frame():
    with torch.serialization.safe_globals([PosixPath]):
        ck = torch.load(CKPT, map_location="cpu", weights_only=True, mmap=True)
    args = SimpleNamespace(checkpoint_training=True, init_from=CKPT, resume=None, seed=None, iterations=None,
                           warmup=None, replay_capacity=None, checkpoint_every=None, num_envs=None,
                           batch_size=None, horizon=None, wm_window=None, real_reset_file=REAL,
                           fail_reset_list=ROOT / "motions/shanshen_duosuomao/reset_points_lean35kfs.csv")
    ec, sched, wm, actor = training_settings(args, ck)
    assert (args.num_envs, wm.batch_size, actor.batch_size, args.warmup) == (4096, 2048, 4096, 40)
    assert (wm.window, wm.batches_per_update, actor.horizon, actor.critic_epochs, actor.critic_minibatches) == (8, 10, 32, 5, 4)
    assert (sched.updates_per_env_step, sched.lr_constant, actor.imu_sat_prob) == (.4, 1e-5, .75)
    torch.manual_seed(3)
    env = NativeMujocoEnv(XML, CONFIG, [MOTION], num_envs=8, replay_capacity=24, device="cpu", training_env_cfg=ec)
    assert env.lib.compact and env.fk_model.ntendon == 2
    np.testing.assert_allclose(env.fk_model.joint("waist_roll_joint").range, [-.72,.72])
    assert (env.heads.reward_cfg.w_joint_vel_hinge, env.heads.reward_cfg.joint_vel_hinge_thr) == (-.1,12)
    bins = env.return_bins
    bins.load_sampler_state(ck)
    assert torch.equal(bins.bin_visits, ck["bin_visits"])
    assert len(env.real_states["frame"]) == 87 and len(env.fail_frames) > 0
    assert ec.real_reset_prob == .2 and ec.fail_reset_frac == .5
    ec.real_reset_prob = 1.0  # 覆盖强制实机状态分支，避免测试依赖随机命中。
    env.reset()
    assert env.real_ep.all()
    assert env.xi[:, 0].min() >= .3 and env.xi[:, 0].max() <= 1.2
    assert torch.unique(env.xi[:, 1]).numel() > 1
    assert torch.isin(env.frame[env.real_ep] - 1, env.real_states["frame"]).all()
    # 固定一行在片尾参考姿态，逐步核对原生采样的末帧与重置时序。
    f = env.lib.clip_last[:1]
    q, dq = env.lib.ref_qpos_qvel(f)
    env._set_states(env.ids[:1], torch.cat([q, dq], dim=-1))
    env.frame[0] = f[0]
    env.real_ep[0] = False
    action = torch.zeros(8,29)
    _, done, _ = env.step(action)
    assert not done[0] and env.frame[0] == f[0] and env.clip_end[0]
    _, done, _ = env.step(action)
    assert done[0] and env.ep_start[0]
    assert bins.bin_visits.sum() > ck["bin_visits"].sum()
