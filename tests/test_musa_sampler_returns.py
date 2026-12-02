"""比较含提前结束的轨迹在回报计算和分箱更新上的 CPU/MUSA 结果。"""
from importlib.util import find_spec

import pytest
import torch

from supermimic.envs.mdp.return_sampler import ReturnBins, ReturnSamplerCfg, discounted_returns


class OneBin:
    num_bins = 1

    def last_frame_of(self, frames):
        return torch.full_like(frames, 1000)


def test_sampler_discounted_returns():
    rewards = torch.linspace(-1.3, 1.2, 128, dtype=torch.float64).reshape(2, 64)
    gp = .99 ** torch.arange(rewards.shape[1], dtype=torch.float64)
    actual = discounted_returns(rewards, gp)
    expected = torch.stack([(rewards[:, i:] * gp[:64-i]).sum(-1) for i in range(64)], dim=-1)
    torch.testing.assert_close(actual, expected, rtol=2e-14, atol=1e-14)


def test_musa_sampler_terminated_episode():
    if find_spec("torch_musa") is None:
        pytest.skip("需要 torch_musa")
    import torch_musa  # noqa: F401
    if not torch.musa.is_available():
        pytest.skip("需要 MUSA 设备")
    rewards = torch.linspace(-1, .2, 3 * 160).reshape(3, 160)
    def run(device):
        bins = ReturnBins(ReturnSamplerCfg(), OneBin(), 3, device, 160)
        bins.ep_len[:] = torch.tensor([88, 120, 160], device=device)
        bins.ep_rewards.copy_(rewards)
        bins.ep_frames[:] = torch.arange(160, device=device)
        ids = torch.arange(3, device=device)
        terminated = torch.tensor([True, False, False], device=device)
        clip_end = torch.tensor([False, True, False], device=device)
        bins.update_returns(ids, terminated, clip_end)
        return bins
    cpu, musa = run("cpu"), run("musa:0")
    torch.testing.assert_close(cpu.metrics["episode_return_to_go"], musa.metrics["episode_return_to_go"].cpu())
    torch.testing.assert_close(cpu.bin_visits, musa.bin_visits.cpu())
    torch.testing.assert_close(cpu.bin_return, musa.bin_return.cpu())
