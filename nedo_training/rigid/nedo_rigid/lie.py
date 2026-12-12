"""Quaternion helpers (xyzw, as Newton) that are safe for autograd at zero rotation."""
import torch

_EPS = 1.0e-24


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack((aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw,
                        aw * bw - ax * bx - ay * by - az * bz), -1)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((-q[..., :3], q[..., 3:]), -1)


def quat_relative(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Right rotation from a to b, with exact zero vector part for identical orientations."""
    b = torch.where((a * b).sum(-1, keepdim=True) < 0, -b, b)
    delta = quat_mul(quat_conj(a), b - a)
    return torch.cat((delta[..., :3], (a * b).sum(-1, keepdim=True)), -1)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    u, w = q[..., :3], q[..., 3:]
    t = 2.0 * torch.linalg.cross(u, v)
    return v + w * t + torch.linalg.cross(u, t)


def quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return quat_rotate(quat_conj(q), v)


def quat_exp(r: torch.Tensor) -> torch.Tensor:
    """Rotation vector to unit quaternion."""
    angle = ((r * r).sum(-1, keepdim=True) + _EPS).sqrt()
    return torch.cat((r * (torch.sin(0.5 * angle) / angle), torch.cos(0.5 * angle)), -1)


def quat_log(q: torch.Tensor) -> torch.Tensor:
    """Unit quaternion to rotation vector, with the angle in [0, pi]."""
    q = torch.where(q[..., 3:] < 0, -q, q)
    v = q[..., :3]
    norm = ((v * v).sum(-1, keepdim=True) + _EPS).sqrt()
    return v * (2.0 * torch.atan2(norm, q[..., 3:]) / norm)


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm(dim=-1, keepdim=True)


def retract(x: torch.Tensor, q: torch.Tensor, step: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply a body step (translation, rotation vector; both in the body frame) on the right."""
    return x + quat_rotate(q, step[..., :3]), quat_normalize(quat_mul(q, quat_exp(step[..., 3:])))
