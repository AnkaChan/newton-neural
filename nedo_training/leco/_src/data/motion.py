"""Shortest-arc resampling of prescribed joint rotations."""

import torch


def _axis_angle_to_quaternion(value: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle vectors to scalar-first unit quaternions."""
    angle = value.norm(dim=-1, keepdim=True)
    half = 0.5 * angle
    small = angle < 1.0e-7
    scale = torch.where(
        small,
        0.5 - angle.square() / 48.0,
        torch.sin(half) / angle.clamp_min(1.0e-12),
    )
    return torch.cat((torch.cos(half), value * scale), dim=-1)


def _quaternion_to_axis_angle(value: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternions to shortest axis-angle vectors."""
    quaternion = torch.nn.functional.normalize(value, dim=-1)
    quaternion = torch.where(quaternion[..., :1] < 0.0, -quaternion, quaternion)
    vector = quaternion[..., 1:]
    vector_norm = vector.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(vector_norm, quaternion[..., :1].clamp_min(0.0))
    scale = torch.where(
        vector_norm < 1.0e-7,
        2.0 + vector_norm.square() / 3.0,
        angle / vector_norm.clamp_min(1.0e-12),
    )
    return vector * scale


def _slerp(
    first: torch.Tensor, second: torch.Tensor, fraction: float
) -> torch.Tensor:
    """Shortest-arc quaternion SLERP with a stable near-identity branch."""
    first = torch.nn.functional.normalize(first, dim=-1)
    second = torch.nn.functional.normalize(second, dim=-1)
    dot = (first * second).sum(dim=-1, keepdim=True)
    second = torch.where(dot < 0.0, -second, second)
    dot = (first * second).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    angle = torch.acos(dot)
    sine = torch.sin(angle)
    interpolated = (
        torch.sin((1.0 - fraction) * angle) / sine.clamp_min(1.0e-12) * first
        + torch.sin(fraction * angle) / sine.clamp_min(1.0e-12) * second
    )
    linear = torch.lerp(first, second, fraction)
    return torch.nn.functional.normalize(
        torch.where(dot > 0.9995, linear, interpolated), dim=-1
    )


def resample(pose, translation, factor):
    if factor == 1:
        return pose, translation
    frames = (len(pose) - 1) * factor + 1
    rotations = _axis_angle_to_quaternion(pose.reshape(-1, 24, 3))
    output_pose = pose.new_empty((frames, 72))
    output_translation = translation.new_empty((frames, 3))
    output_pose[::factor], output_translation[::factor] = pose, translation
    for offset in range(1, factor):
        fraction = offset / factor
        output_pose[offset::factor] = _quaternion_to_axis_angle(
            _slerp(rotations[:-1], rotations[1:], fraction)).reshape(-1, 72)
        output_translation[offset::factor] = torch.lerp(translation[:-1], translation[1:], fraction)
    return output_pose, output_translation
