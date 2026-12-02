"""两种训练采样器共享的回报分箱和检查点状态。算法和默认参数来自上游 v1.1。"""

import math
from dataclasses import dataclass
from typing import Literal

import torch


# Visit count given to every bin of a checkpoint that predates the counters (resumed without a sampler reset): large
# enough that the count-based rate is always ema_alpha, small enough that int32 increments never overflow.
VISITS_SATURATED = 2**30


def discounted_returns(rewards: torch.Tensor, gamma_powers: torch.Tensor) -> torch.Tensor:
    """与上游相同的双精度逆序累积求和。MUSA 的 InclusiveScan 内核尚不支持 float64。"""
    device = rewards.device
    if device.type == "musa":
        # 只传输已结束的 episode。保留 float64，让远端步的回报和分箱更新与原公式一致。
        rewards = rewards.cpu()
        gamma_powers = gamma_powers.cpu()
    disc = rewards * gamma_powers[None, :]
    rtg = torch.flip(torch.cumsum(torch.flip(disc, [1]), 1), [1]) / gamma_powers[None, :]
    return rtg.to(device)


def achievable_return(k: torch.Tensor, r_max: float, gamma: float) -> torch.Tensor:
    """Maximum discounted return over k remaining reward steps: r_max (1 - gamma^k) / (1 - gamma)."""
    return r_max * (1.0 - torch.pow(torch.as_tensor(gamma, dtype=torch.float64, device=k.device), k.double())) / (1.0 - gamma)


def cap_per_clip(hard: torch.Tensor, bin_clip: torch.Tensor, num_clips: int, cap: float, iters: int = 50) -> torch.Tensor:
    """Water-fill a bin distribution so that no clip holds more than `cap` of the mass (excess goes to the other
    clips in proportion to their mass). cap <= 0 or cap * num_clips <= 1 (infeasible) returns `hard` unchanged."""
    if cap <= 0.0 or cap * num_clips <= 1.0:
        return hard
    p = hard / hard.sum()
    capped = torch.zeros(num_clips, dtype=torch.bool, device=hard.device)
    for _ in range(iters):
        m = torch.zeros(num_clips, dtype=p.dtype, device=p.device).index_add_(0, bin_clip, p)
        over = (m > cap * (1 + 1e-6)) & ~capped
        if not over.any():
            break
        capped |= over
        scale = torch.ones_like(m)
        scale[capped] = cap / m[capped].clamp_min(1e-30)
        free_mass = m[~capped].sum()
        if free_mass > 0:
            scale[~capped] = (1.0 - cap * capped.sum()) / free_mass
        p = p * scale[bin_clip]
    return p


@dataclass(kw_only=True)
class ReturnSamplerCfg:
    sampling_mode: Literal["return", "uniform", "start"] = "return"
    # Return-based sampling (plan D14).
    uniform_ratio: float = 0.5
    hard_ratio: float = 0.4
    memory_ratio: float = 0.1
    softmax_temp: float = 25.0  # paper: 25
    g_max: float = 10.0  # r_max / (1 - gamma)
    max_step_reward: float = 0.1  # r_max (5 positive terms x dt 0.02)
    # "horizon": each step's return is normalised by the return achievable over its horizon (module docstring;
    # fixes the clip-tail-bin bias of const). "const": single G_max (e1-e11b behaviour).
    gmax_mode: Literal["const", "horizon"] = "horizon"
    # Deviation from the paper, 0 = off: max fraction of the hard (softmax) share any single clip may take.
    hard_clip_cap: float = 0.0
    # Deviation from the paper, 0 = off: fraction of non-"start" resets placed uniformly in the window_s seconds
    # before a known failure frame (fail_reset_list: benchmark json or name,fail_step csv).
    fail_reset_frac: float = 0.0
    fail_reset_list: str | None = None
    fail_reset_window_s: float = 3.0
    # Deviation from the paper, 0 = off: probability that a (non-forced) reset starts from a real-log state of
    # real_reset_file (module docstring); real_reset_vel: root linear velocity "clip" | "foot" | "mix" (50/50).
    real_reset_prob: float = 0.0
    real_reset_file: str | None = None
    real_reset_vel: str = "mix"
    real_reset_dz: tuple[float, float] = (-0.01, 0.01)  # [m]
    real_reset_dvz: float = 0.2  # [m/s]
    real_reset_tilt_deg: float = 3.0  # roll / pitch, each U(-x, x)
    real_reset_joint_pos_noise: float = 0.02  # [rad]
    real_reset_joint_vel_noise: float = 0.3  # [rad/s]
    gamma: float = 0.99
    ema_alpha: float = 0.05  # G_b EMA rate; with count_warmstart the floor alpha_min of max(alpha_min, 1/(n_b+1))
    # Count-based warm start of G_b (module docstring): first visit sets G_b to the observed return.
    count_warmstart: bool = True
    memory_alpha: float = 0.01
    min_remaining_steps: int = 100
    max_logged_steps: int = 1024


class ReturnBins:
    def __init__(self, cfg, library, num_envs, device, max_ep_steps):
        self.cfg, self.library = cfg, library
        self.num_envs, self.device = num_envs, device
        self.metrics = {k: torch.zeros(num_envs, device=device) for k in ("sampling_entropy", "episode_return_to_go")}
        self._init_bin_state(max_ep_steps)

    def _init_bin_state(self, max_ep_steps):
        cfg, lib, n = self.cfg, self.library, self.num_envs
        assert cfg.gmax_mode in ("const", "horizon"), cfg.gmax_mode
        self.bin_return = torch.full((lib.num_bins,), cfg.g_max, device=self.device)
        self.bin_memory = torch.full((lib.num_bins,), 1.0 / lib.num_bins, device=self.device)
        self.bin_visits = torch.zeros(lib.num_bins, dtype=torch.int32, device=self.device)  # n_b: EMA updates so far
        self.max_ep_steps = max_ep_steps
        self.ep_rewards = torch.zeros(n, self.max_ep_steps, device=self.device)
        self.ep_bins = torch.zeros(n, self.max_ep_steps, dtype=torch.long, device=self.device)
        self.ep_frames = torch.zeros(n, self.max_ep_steps, dtype=torch.long, device=self.device)
        self.ep_len = torch.zeros(n, dtype=torch.long, device=self.device)
        self._gamma_pow = cfg.gamma ** torch.arange(self.max_ep_steps, device=self.device, dtype=torch.float64)
        self.bootstrap_fn = None  # optional: env_ids -> value estimate for truncated episodes

    def record_rewards(self, ids, reward, frames):
        pos = self.ep_len[ids].clamp_max(self.max_ep_steps - 1)
        self.ep_rewards[ids, pos] = reward[ids]
        self.ep_bins[ids, pos] = self.library.bin_of_frame(frames[ids])
        self.ep_frames[ids, pos] = frames[ids]
        self.ep_len[ids] = torch.minimum(self.ep_len[ids] + 1, torch.full_like(pos, self.max_ep_steps))

    def update_returns(self, env_ids: torch.Tensor, terminated: torch.Tensor, clip_end: torch.Tensor) -> None:
        """Fold the finished episodes' discounted returns-to-go into the per-bin estimates."""
        cfg = self.cfg
        lens = self.ep_len[env_ids]
        if lens.sum() == 0:
            return
        T = int(lens.max().item())
        r = self.ep_rewards[env_ids, :T].double()
        bins = self.ep_bins[env_ids, :T]
        tmask = torch.arange(T, device=self.device)[None, :] < lens[:, None]
        r = r * tmask
        gp = self._gamma_pow[:T]
        # Return-to-go R_t = sum_{s>=t} gamma^{s-t} r_s via a reverse cumulative sum.
        rtg = discounted_returns(r, gp)
        # Truncated (timed-out) episodes: bootstrap with the critic if available, otherwise
        # drop the steps too close to the truncation point (plan D14).
        truncated = ~terminated & ~clip_end
        if truncated.any():
            if self.bootstrap_fn is not None:
                v = self.bootstrap_fn(env_ids).double()  # (n,)
                remaining = (lens[:, None] - torch.arange(T, device=self.device)[None, :]).clamp_min(0).double()
                rtg = rtg + truncated[:, None] * (cfg.gamma ** remaining) * v[:, None]
            else:
                remaining = lens[:, None] - torch.arange(T, device=self.device)[None, :]
                tmask = tmask & ~(truncated[:, None] & (remaining < cfg.min_remaining_steps))
        if cfg.gmax_mode == "horizon":
            # Put each step on the G_max scale by the return achievable over its horizon (module docstring).
            # Clip-end and truncated episodes: k = steps left in the episode (a clip-end episode rewards the last
            # frame twice: the step that reaches it and the time-out step). Terminated episodes: k = frames left to
            # the clip end (+1 for that time-out step), so a fall forfeits the remaining steps as zero reward.
            steps_left = (lens[:, None] - torch.arange(T, device=self.device)[None, :]).clamp_min(1)
            frames = self.ep_frames[env_ids, :T]
            frames_left = self.library.last_frame_of(frames) - frames + 2
            k = torch.where(terminated[:, None] & ~clip_end[:, None], frames_left, steps_left)
            scale = cfg.g_max / achievable_return(k, cfg.max_step_reward, cfg.gamma)
            if self.bootstrap_fn is not None:
                scale = torch.where(truncated[:, None], torch.ones_like(scale), scale)
            rtg = rtg * scale
        valid = tmask.reshape(-1)
        b = bins.reshape(-1)[valid]
        g = rtg.reshape(-1)[valid].float()
        if b.numel() == 0:
            return
        sums = torch.zeros(self.library.num_bins, device=self.device).index_add_(0, b, g)
        cnts = torch.zeros(self.library.num_bins, device=self.device).index_add_(0, b, torch.ones_like(g))
        touched = cnts > 0
        mean = sums[touched] / cnts[touched]
        old = self.bin_return[touched]
        new = (1 - cfg.ema_alpha) * old + cfg.ema_alpha * mean
        visits = self.bin_visits[touched]
        if cfg.count_warmstart:
            # Count-based rate alpha_b = max(ema_alpha, 1/(n_b+1)) (module docstring); bins past the warm-up take the
            # fixed-rate branch above unchanged (bit-identical to the plain EMA).
            w = 1.0 / (visits.float() + 1.0)
            new = torch.where(w > cfg.ema_alpha, (1 - w) * old + w * mean, new)
        self.bin_return[touched] = new
        self.bin_visits[touched] = (visits + 1).clamp_max(VISITS_SATURATED)
        self.metrics["episode_return_to_go"][env_ids] = rtg[:, 0].float()
        self.ep_len[env_ids] = 0

    def reset_sampler_state(self) -> None:
        """G_b <- G_max, memory <- uniform, n_b <- 0 (fresh-start sampler statistics)."""
        self.bin_return.fill_(self.cfg.g_max)
        self.bin_memory.fill_(1.0 / self.library.num_bins)
        self.bin_visits.zero_()

    def sampler_state(self) -> dict[str, torch.Tensor]:
        """Checkpoint entries of the sampler statistics."""
        return {"bin_return": self.bin_return, "bin_memory": self.bin_memory, "bin_visits": self.bin_visits}

    def load_sampler_state(self, ck: dict) -> str:
        """Load sampler statistics from a checkpoint dict (refused if the bins differ). A checkpoint without visit
        counters (written before count_warmstart) gets n_b = VISITS_SATURATED so its bins keep the plain EMA."""
        nb = self.bin_return.shape[0]
        if ck["bin_return"].shape[0] != nb:
            raise ValueError(
                f"checkpoint sampler has {ck['bin_return'].shape[0]} bins, library has {nb}: the library changed; "
                "pass --resume-reset-sampler"
            )
        self.bin_return.copy_(ck["bin_return"])
        self.bin_memory.copy_(ck["bin_memory"])
        if "bin_visits" in ck:
            self.bin_visits.copy_(ck["bin_visits"])
            return "sampler state loaded"
        self.bin_visits.fill_(VISITS_SATURATED)
        return "sampler state loaded (no visit counters in checkpoint: n_b saturated, plain EMA as before)"

    def hard_distribution(self) -> torch.Tensor:
        """The paper's hard-bin distribution softmax_b(-T G_b / G_max), optionally capped per clip."""
        cfg = self.cfg
        hard = torch.softmax(-cfg.softmax_temp * self.bin_return / cfg.g_max, dim=0)
        if cfg.hard_clip_cap > 0:
            hard = cap_per_clip(hard, self.library.bin_clip, self.library.num_clips, cfg.hard_clip_cap)
        return hard

    def _sample_frames_mixture(self, n: int) -> torch.Tensor:
        lib = self.library
        cfg = self.cfg
        if cfg.sampling_mode == "uniform":
            # Uniform over frames (long clips get proportionally more starts), leaving >= 2 steps.
            f = torch.randint(0, lib.num_frames, (n,), device=self.device)
            return torch.minimum(f, lib.last_frame_of(f) - 2).clamp_min(0)
        assert cfg.sampling_mode == "return"
        hard = self.hard_distribution()
        self.bin_memory = (1 - cfg.memory_alpha) * self.bin_memory + cfg.memory_alpha * hard
        p = (
            cfg.uniform_ratio / lib.num_bins
            + cfg.hard_ratio * hard
            + cfg.memory_ratio * self.bin_memory / self.bin_memory.sum()
        )
        p = p / p.sum()
        b = torch.multinomial(p, n, replacement=True)
        u = torch.rand(n, device=self.device)
        f = lib.bin_start[b] + (u * (lib.bin_end[b] - lib.bin_start[b]).float()).long()
        f = torch.minimum(f, lib.last_frame_of(f) - 2).clamp_min(lib.clip_start[lib.frame_clip[f]])
        ent = -(p * (p + 1e-12).log()).sum() / math.log(max(lib.num_bins, 2))
        self.metrics["sampling_entropy"][:] = ent
        return f

