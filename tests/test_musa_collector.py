"""检查物理采样、终止帧和回放边界。先运行 scripts/musa/prepare_assets.py。"""

from pathlib import Path

import numpy as np
import pytest
import torch

from supermimic.envs.native_mujoco import NativeMujocoEnv


ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "data/mjlab/g1.xml"
CFG = ROOT / "deploy_artifacts/e24_0355000/deploy_config.json"
MOTION = ROOT / "data/npz/lean35kfs_only/shanshen_duosuomao_lean35kfs_pad2.npz"


@pytest.mark.skipif(not all(p.exists() for p in (XML, CFG, MOTION)), reason="需要 v1.1 示例输入")
def test_native_transition_and_clip_boundary():
    torch.manual_seed(5)
    env = NativeMujocoEnv(XML, CFG, [MOTION], num_envs=2, replay_capacity=24, device="cpu",
                          action_noise_std=0.0, obs_noise=False)
    obs = env.reset()
    assert obs["policy"].shape == (2, 930)
    assert obs["goal"].shape == (2, 680)
    state = env.state.clone()
    env.frame[0] = env.lib.last_frame_of(env.frame[:1])[0]
    target = env.frame.clone()
    action = torch.zeros(2, 29)
    reward, done, _ = env.step(action)
    buf = env.buffer
    assert torch.isfinite(reward).all()
    torch.testing.assert_close(buf.s[:, 0], state)
    torch.testing.assert_close(buf.r[:, 0], reward)
    torch.testing.assert_close(buf.frame[:, 0], target)
    assert done[0] and buf.terminal[0, 1] and buf.ep_start[0, 0]
    # 回放先保留终止状态，再从新 episode 的物理状态开始。
    assert buf.ep_id[0, 0] == buf.ep_id[0, 1]
    next_state = np.concatenate((env.data[0].qpos, env.data[0].qvel))
    np.testing.assert_allclose(env.state[0].numpy(), next_state, atol=1e-6)
    env.step(action)
    assert buf.ep_start[0, 2] and buf.ep_id[0, 2] != buf.ep_id[0, 1]
    assert not buf.window_mask(1)[0, 1]
