"""在 S4000 上比较真实 G1 的 4 个物理子步。使用 scripts/musa/prepare_assets.py 的默认路径。"""

from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch


def test_g1_four_musa_substeps():
    pytest.importorskip("torch_musa")
    if not torch.musa.is_available():
        pytest.skip("需要 MUSA 设备")
    pytest.importorskip("mujoco_warp")
    from supermimic.deploy.core import DeployConfig
    from supermimic.envs.warp_musa import WarpMusaEnv

    root = Path(__file__).resolve().parents[1]
    xml = root / "data/mjlab/g1.xml"
    cfg = root / "deploy_artifacts/e24_0355000/deploy_config.json"
    motion = root / "data/npz/lean35kfs_only/shanshen_duosuomao_lean35kfs_pad2.npz"
    if not all(p.exists() for p in (xml, cfg, motion)):
        pytest.skip("请先准备 v1.1 的示例资产")
    env = WarpMusaEnv(xml, cfg, [motion], num_envs=2, replay_capacity=24,
                      device="musa:0", action_noise_std=0.0, obs_noise=False)
    model, q0 = env.fk_model, DeployConfig.load(cfg).default_joint_pos
    floor = model.geom("floor").id
    cpu = [mujoco.MjData(model) for _ in range(2)]

    def contacts(data):
        return sum(floor in c.geom for c in data.contact[:data.ncon])

    # 找到当前站姿刚好接地的髋部高度，再分别抬起 25 cm 和压入 0.3 mm。
    data = cpu[1]
    data.qpos[7:] = q0
    low, high = 0.4, 1.2
    for _ in range(30):
        mid = (low + high) / 2
        data.qpos[2] = mid
        mujoco.mj_forward(model, data)
        if contacts(data):
            low = mid
        else:
            high = mid
    for data, z in zip(cpu, (high + 0.25, low - 0.0003)):
        mujoco.mj_resetData(model, data)
        data.qpos[2] = z
        data.qpos[7:] = q0
        data.ctrl[:] = q0
        # 让 CPU 的初态和 Warp 实际接收的 fp32 数值精确一致。
        data.qpos[:] = data.qpos.astype(np.float32)
        mujoco.mj_forward(model, data)
    assert contacts(cpu[0]) == 0 and contacts(cpu[1]) > 0
    initial = np.stack([np.concatenate((d.qpos, d.qvel)) for d in cpu])
    env._set_states(env.ids, torch.tensor(initial, device=env.device, dtype=torch.float32))
    targets = torch.tensor(np.tile(q0, (2, 1)), device=env.device, dtype=torch.float32)
    gpu = env._advance(targets).cpu().numpy()
    for i, data in enumerate(cpu):
        mujoco.mj_step(model, data, nstep=4)
        q_error = np.max(np.abs(gpu[i, :36] - data.qpos))
        v_error = np.max(np.abs(gpu[i, 36:] - data.qvel))
        print(f"world={i} ground_contacts={contacts(data)} max_abs_qpos={q_error:.3g} max_abs_qvel={v_error:.3g}")
        assert q_error < 1e-4 and v_error < 1e-3
    # 仅重置环境 0，检查同一张卡上的另一个环境保留其动态状态。
    state_one = torch.cat((env.qpos[1], env.qvel[1])).clone()
    env._set_states(env.ids[:1], torch.tensor(initial[:1], device=env.device, dtype=torch.float32))
    torch.testing.assert_close(torch.cat((env.qpos[1], env.qvel[1])), state_one, rtol=0, atol=0)
