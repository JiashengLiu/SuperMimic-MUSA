"""上游失败窗口与实机落地状态的采样函数，供两种物理后端共同使用。"""

import math
from pathlib import Path

import torch

from supermimic.envs.mdp.motion_library import MotionLibrary
from supermimic.kinematics.rotations import quat_apply, quat_mul


def sample_uniform(lo, hi, shape, device):
    return lo + (hi - lo) * torch.rand(shape, device=device)


def quat_from_euler_xyz(roll, pitch, yaw):
    cr, cp, cy = torch.cos(roll / 2), torch.cos(pitch / 2), torch.cos(yaw / 2)
    sr, sp, sy = torch.sin(roll / 2), torch.sin(pitch / 2), torch.sin(yaw / 2)
    return torch.stack((cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy,
                        cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy), dim=-1)


def load_real_reset_states(path: str | Path, lib: MotionLibrary, device) -> dict[str, torch.Tensor]:
    """Real-log reset states (scripts/data/build_real_reset_states.py npz) as device tensors; ``frame`` is the global
    library frame of each state (clip start + ref_frame), root_pos is relative to the env origin."""
    import numpy as np

    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    clip = str(d["clip"])
    names = [c.name for c in lib.clips]
    if clip not in names:
        raise ValueError(f"real-reset file {path}: clip {clip!r} is not in the motion library")
    ci = names.index(clip)
    rf = torch.as_tensor(d["ref_frame"].astype(np.int64), device=device)
    length = int(lib.clip_len[ci])
    if int(rf.min()) < 0 or int(rf.max()) > length - 3:
        raise ValueError(f"real-reset file {path}: ref frames {int(rf.min())}..{int(rf.max())} outside clip {clip} (len {length})")
    t = lambda k: torch.as_tensor(d[k], dtype=torch.float32, device=device)  # noqa: E731
    out = {k: t(k) for k in ("joint_pos", "joint_vel", "root_pos", "root_quat", "root_ang_vel_b", "root_lin_vel_clip", "root_lin_vel_foot")}
    out["frame"] = lib.clip_start[ci] + rf
    out["source"] = torch.as_tensor(d["source"].astype(np.int64), device=device)
    assert out["joint_pos"].shape[1] == 29 and out["root_quat"].shape[1] == 4, (out["joint_pos"].shape, out["root_quat"].shape)
    return out


def load_fail_points(path: str | Path) -> list[tuple[str, int]]:
    """(clip name, fail step) pairs from a benchmark json ({"clips": [{name, failed, fail_step}, ...]}, as written
    by scripts/eval_benchmark.py) or a text/csv file of `name,fail_step` lines."""
    import json

    path = Path(path)
    if path.suffix == ".json":
        d = json.loads(path.read_text())
        clips = d["clips"] if isinstance(d, dict) else d
        return [(c["name"], int(c["fail_step"])) for c in clips if c.get("failed") and int(c.get("fail_step", -1)) > 0]
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, step = [x.strip() for x in line.split(",")[:2]]
        if not step.lstrip("-").isdigit():  # header
            continue
        out.append((name, int(step)))
    return out


def sample_real_states(rs, cfg, n, device, idx=None):
    j = torch.randint(0, rs["frame"].shape[0], (n,), device=device) if idx is None else idx
    if cfg.real_reset_vel == "clip":
        foot = torch.zeros(n, dtype=torch.bool, device=device)
    elif cfg.real_reset_vel == "foot":
        foot = torch.ones(n, dtype=torch.bool, device=device)
    else:
        foot = torch.rand(n, device=device) < 0.5
    lin = torch.where(foot[:, None], rs["root_lin_vel_foot"][j], rs["root_lin_vel_clip"][j])
    pos = rs["root_pos"][j].clone()
    pos[:, 2] += sample_uniform(cfg.real_reset_dz[0], cfg.real_reset_dz[1], (n,), device=device)
    lin = lin.clone()
    lin[:, 2] += sample_uniform(-cfg.real_reset_dvz, cfg.real_reset_dvz, (n,), device=device)
    t = math.radians(cfg.real_reset_tilt_deg)
    rp = sample_uniform(-t, t, (n, 2), device=device)
    quat = quat_mul(quat_from_euler_xyz(rp[:, 0], rp[:, 1], torch.zeros_like(rp[:, 0])), rs["root_quat"][j])
    ang_w = quat_apply(quat, rs["root_ang_vel_b"][j])
    jp, jv = cfg.real_reset_joint_pos_noise, cfg.real_reset_joint_vel_noise
    q = rs["joint_pos"][j] + sample_uniform(-jp, jp, (n, 29), device=device)
    dq = rs["joint_vel"][j] + sample_uniform(-jv, jv, (n, 29), device=device)
    return {"frame": rs["frame"][j], "root_pos": pos, "root_quat": quat, "root_lin_vel": lin, "root_ang_vel": ang_w,
            "joint_pos": q, "joint_vel": dq, "index": j, "foot_vel": foot}


def apply_fail_resets(f, fail_frames, lib, frac, window_s, dt):
    n = f.shape[0]
    use = torch.rand(n, device=f.device) < frac
    j = torch.randint(0, fail_frames.shape[0], (n,), device=f.device)
    ff = fail_frames[j]
    cs = lib.clip_start[lib.frame_clip[ff]]
    w = max(1, int(round(window_s / dt)))  # one reference frame per env step
    back = torch.randint(1, w + 1, (n,), device=f.device)
    g = torch.minimum(ff - back, lib.last_frame_of(ff) - 2).clamp_min(cs)
    return torch.where(use, g, f)

