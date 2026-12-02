"""Rotation helpers (torch, batched, quaternions in **wxyz**).

Uses mjlab's primitives when installed and pure PyTorch on standalone MuJoCo.
Both implementations use the same wxyz convention. Adds the few
operations the world model needs: rotation-vector exp/log, 6D rotation
representation and heading (yaw) frames.

All functions are differentiable and work on arbitrary leading batch dims.
"""

from __future__ import annotations

import math
from importlib.util import find_spec

import torch

_EPS = 1.0e-8


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp_min(_EPS)


def quat_canonical(q: torch.Tensor) -> torch.Tensor:
    """Flip sign so that w >= 0 (removes the double cover ambiguity)."""
    return torch.where(q[..., :1] < 0, -q, q)


def quat_from_rotvec(v: torch.Tensor) -> torch.Tensor:
    """Exponential map: rotation vector (angle * axis) -> unit quaternion (wxyz).

    Uses a Taylor expansion of sin(a/2)/a near zero so gradients stay finite at v = 0.
    """
    angle_sq = (v * v).sum(-1, keepdim=True)
    angle = torch.sqrt(angle_sq.clamp_min(1e-30))
    half = 0.5 * angle
    small = angle < 1e-4
    # sin(half)/angle with series fallback: 1/2 - angle^2/48
    k = torch.where(small, 0.5 - angle_sq / 48.0, torch.sin(half) / angle)
    w = torch.where(small, 1.0 - angle_sq / 8.0, torch.cos(half))
    return torch.cat([w, v * k], dim=-1)


def rotvec_from_quat(q: torch.Tensor) -> torch.Tensor:
    """Logarithmic map: unit quaternion (wxyz) -> rotation vector in (-pi, pi]."""
    q = quat_canonical(q)
    w = q[..., :1]
    xyz = q[..., 1:]
    s = xyz.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(s, w)
    small = s < 1e-6
    # angle / sin(angle/2) == angle / s ; series: 2 + angle^2/12 ... (with s ~ angle/2)
    k = torch.where(small, 2.0 + (angle * angle) / 12.0, angle / torch.where(small, torch.ones_like(s), s))
    return xyz * k


def quat_integrate(q: torch.Tensor, dtheta_body: torch.Tensor) -> torch.Tensor:
    """Apply a body-frame rotation increment: q ⊗ exp(dtheta)."""
    return quat_normalize(quat_mul(q, quat_from_rotvec(dtheta_body)))


def rot6d_from_quat(q: torch.Tensor) -> torch.Tensor:
    """First two columns of the rotation matrix, flattened (..., 6)."""
    m = matrix_from_quat(q)
    return m[..., :, :2].reshape(*q.shape[:-1], 6)


def heading_yaw(q: torch.Tensor) -> torch.Tensor:
    """Yaw angle of the heading frame of q (rotation of the body x-axis about world z)."""
    w, x, y, z = q.unbind(-1)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def quat_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack([torch.cos(half), zeros, zeros, torch.sin(half)], dim=-1)


def heading_quat(q: torch.Tensor) -> torch.Tensor:
    """Unit quaternion of the pure-yaw heading frame (same as mjlab yaw_quat, but via atan2)."""
    return quat_from_yaw(heading_yaw(q))


def wrap_to_pi(a: torch.Tensor) -> torch.Tensor:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def projected_gravity(q_body_w: torch.Tensor) -> torch.Tensor:
    """Gravity direction (0,0,-1) expressed in the body frame."""
    g = torch.tensor([0.0, 0.0, -1.0], dtype=q_body_w.dtype, device=q_body_w.device)
    g = g.expand(*q_body_w.shape[:-1], 3)
    return quat_apply_inverse(q_body_w, g)


if find_spec("mjlab") is not None:
    from mjlab.utils.lab_api.math import (
        matrix_from_quat, quat_apply, quat_apply_inverse, quat_box_minus, quat_conjugate,
        quat_error_magnitude, quat_from_angle_axis, quat_inv, quat_mul, yaw_quat,
    )
else:
    yaw_quat = heading_quat

    def quat_conjugate(q):
        return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)

    def quat_inv(q, eps=1e-9):
        return quat_conjugate(q) / q.square().sum(-1, keepdim=True).clamp_min(eps)

    def quat_mul(a, b):
        aw, av = a[..., :1], a[..., 1:]
        bw, bv = b[..., :1], b[..., 1:]
        return torch.cat([aw * bw - (av * bv).sum(-1, keepdim=True),
                          aw * bv + bw * av + torch.cross(av, bv, dim=-1)], dim=-1)

    def quat_apply(q, v):
        axis = q[..., 1:]
        t = 2 * torch.cross(axis, v, dim=-1)
        return v + q[..., :1] * t + torch.cross(axis, t, dim=-1)

    def quat_apply_inverse(q, v):
        return quat_apply(quat_conjugate(q), v)

    def matrix_from_quat(q):
        w, x, y, z = quat_normalize(q).unbind(-1)
        return torch.stack([
            1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y),
            2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x),
            2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y),
        ], dim=-1).reshape(*q.shape[:-1], 3, 3)

    def quat_from_angle_axis(angle, axis):
        half = 0.5 * angle.unsqueeze(-1)
        return quat_normalize(torch.cat([half.cos(), half.sin() * torch.nn.functional.normalize(axis, dim=-1)], dim=-1))

    def quat_box_minus(a, b):
        return rotvec_from_quat(quat_mul(a, quat_conjugate(b)))

    def quat_error_magnitude(a, b):
        return quat_box_minus(a, b).norm(dim=-1)
