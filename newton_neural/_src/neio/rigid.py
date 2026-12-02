# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``NeIORigid``: the learned optimizer of articulated rigid bodies.

One node per body, one edge per body-body joint. The inputs of a body are the current gradient and the (gradient,
direction) pairs of the last ``history_window`` iterations, each a 6-vector (translation, rotation) in the body
frame. The translation part of a gradient is a force [N], the rotation part a torque [N m]; each part is divided by
its own RMS over the free bodies of the object. The network gives one direction per body and two step scales per
normalisation group, a length [m] and an angle [rad]. ``iterate`` returns the step in the world frame, and the
solver applies it.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import newton
import numpy as np
import torch
import warp as wp
from newton import JointType
from torch import Tensor

from .learned import LearnedOptimizer
from .network import group_amax, group_sum, history_features
from .optimizer import NeIOStateData

if TYPE_CHECKING:
    from ..solvers.solver_neio import SolverNeIO

_SETTINGS = {
    "width": (192,),
    "vector_size": (6,),
    "scale_size": (2,),
    "depth": (1,),
}
"""Network settings of a rigid checkpoint with the values this optimizer supports. ``input_size``,
``history_window``, the two start scales and the carry ratio are checked on their own."""


def quat_rotate(q: Tensor, v: Tensor) -> Tensor:
    """Rotate ``v`` [N, 3] by the quaternions ``q`` [N, 4] (x, y, z, w)."""
    u, w = q[:, :3], q[:, 3:4]
    t = 2.0 * torch.linalg.cross(u, v)
    return v + w * t + torch.linalg.cross(u, t)


def quat_rotate_inv(q: Tensor, v: Tensor) -> Tensor:
    """Rotate ``v`` by the inverse of ``q``."""
    u, w = q[:, :3], q[:, 3:4]
    t = 2.0 * torch.linalg.cross(u, v)
    return v - w * t + torch.linalg.cross(u, t)


def quat_relative(a: Tensor, b: Tensor) -> Tensor:
    """The rotation ``inverse(a) * b`` [N, 4]; its vector part is exactly zero for equal orientations."""
    b = torch.where((a * b).sum(-1, keepdim=True) < 0, -b, b)
    ax, ay, az, aw = (-a[:, 0], -a[:, 1], -a[:, 2], a[:, 3])  # the conjugate of a
    dx, dy, dz, dw = (b - a).unbind(-1)
    vector = torch.stack(
        (
            aw * dx + ax * dw + ay * dz - az * dy,
            aw * dy - ax * dz + ay * dw + az * dx,
            aw * dz + ax * dy - ay * dx + az * dw,
        ),
        -1,
    )
    return torch.cat((vector, (a * b).sum(-1, keepdim=True)), -1)


def body_objects(model: newton.Model) -> np.ndarray:
    """Object of each body: its articulation in its world; a body in no articulation is an object of its own.

    A body belongs to the articulation of a joint that has it as the parent or as the child; the child joint wins.
    """
    body_count = int(model.body_count)
    label = -1 - np.arange(body_count, dtype=np.int64)
    if int(model.joint_count) and model.joint_articulation is not None:
        parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
        articulation = model.joint_articulation.numpy()
        # A root link can occur only as a parent. Child membership takes precedence.
        for index in (parent, child):
            valid = (index >= 0) & (articulation >= 0)
            label[index[valid]] = articulation[valid]
    world = model.body_world.numpy() if model.body_world is not None else np.zeros(body_count, dtype=np.int64)
    _, compact = np.unique(np.stack((world, label), axis=1), axis=0, return_inverse=True)
    return compact.reshape(-1).astype(np.int64)


def object_rms(gradient: Tensor, group: Tensor, free_count: Tensor) -> Tensor:
    """RMS of the translation part and of the rotation part of ``gradient`` [N, 6] over the free bodies of each
    object, per body [N, 6]: the first value three times, then the second three times.

    ``gradient`` is zero on the kinematic rows; ``free_count`` [G] is the number of free bodies per object. The
    gradient is divided by the largest entry of its object and part before it is squared, because a late gradient
    of a stiff contact can exceed the square root of the largest float32.
    """
    group_count = int(free_count.shape[0])
    triples = gradient.reshape(-1, 2, 3)
    parts = []
    for part in range(2):
        value = triples[:, part]
        peak = group_amax(value.abs().amax(-1), group, group_count)
        scaled = value / torch.where(peak > 0, peak, torch.ones_like(peak))[group, None]
        total = group_sum(scaled.square().sum(-1), group, group_count)
        parts.append(peak * (total / (3.0 * free_count.to(gradient.dtype).clamp_min(1.0))).sqrt())
    rms = torch.stack(parts, -1)[group].clamp_min(torch.finfo(gradient.dtype).tiny)
    return rms.repeat_interleave(3, dim=-1)


class NeIORigid(LearnedOptimizer):
    """NeIO rigid: the optimizer of the bodies.

    Args:
        checkpoint: File in the newton-neural checkpoint format. ``None`` loads the rigid file of the package.
        scale_by: The bodies that share one pair of step scales. ``"world"``: all bodies of one world, the group
            that the network of the package trained with. ``"articulation"``: the bodies of one articulation; a
            body in no articulation is its own group. The gradient RMS is per articulation in both.
        history_at_step_start: What the first iteration of a step sees of the last step; see
            :class:`~newton_neural._src.neio.learned.LearnedOptimizer`. ``None`` is ``"carry"``, the value that the
            network of the package trained with. Temporary option.
    """

    scale_by_values = ("world", "articulation")
    history_at_step_start_default = "carry"
    packaged_checkpoint = "neio_rigid.pt"

    def _check_settings(self, settings: dict[str, Any]) -> None:
        _check_closed_settings(self.checkpoint, settings, _SETTINGS)
        window = settings["history_window"]
        if type(window) is not int or window < 1:
            raise ValueError(f"{self.checkpoint}: history_window = {window!r}; it must be a positive integer")
        if settings["input_size"] != 6 + 12 * window:
            raise ValueError(
                f"{self.checkpoint}: input_size = {settings['input_size']!r}; a rigid network with a history "
                f"window of {window} has {6 + 12 * window} inputs"
            )
        scale = settings["initial_rotational_scale"]
        if not (isinstance(scale, float) and math.isfinite(scale) and scale > 0.0):
            raise ValueError(f"{self.checkpoint}: initial_rotational_scale = {scale!r}; it must be a positive number")
        ratio = settings["scale_carry_ratio"]
        if not (isinstance(ratio, float) and math.isfinite(ratio) and ratio >= 1.0):
            raise ValueError(f"{self.checkpoint}: scale_carry_ratio = {ratio!r}; it must be a number of at least 1")

    def bind(self, solver: SolverNeIO) -> None:
        """Attach to ``solver``: the joint graph, the object and the normalisation group of each body, and a fresh
        history."""
        super().bind(solver)
        self._deploy(solver)
        model = solver.model
        device = torch.device(wp.device_to_torch(model.device))
        body_count = int(model.body_count)
        pairs = np.zeros((0, 2), dtype=np.int64)
        if int(model.joint_count):
            parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
            kind = model.joint_type.numpy()
            enabled = model.joint_enabled.numpy().astype(bool)
            keep = (parent >= 0) & (child >= 0) & enabled & (kind != int(JointType.FREE))
            pairs = np.stack((parent[keep], child[keep]), -1).astype(np.int64)
        free = wp.to_torch(solver.body_inv_mass_effective) > 0.0
        world = (
            wp.to_torch(model.body_world) if model.body_world is not None else torch.zeros(body_count, device=device)
        )
        body_object = torch.as_tensor(body_objects(model), device=device)
        if self.scale_by == "world":
            _, compact = np.unique(world.cpu().numpy(), return_inverse=True)
            group = torch.as_tensor(compact.astype(np.int64), device=device)
        else:
            group = body_object
        self._set_graph(torch.as_tensor(pairs, device=device), body_count, group, free, world)
        with torch.inference_mode(False):
            self.body_object = body_object.clone()
            object_count = int(body_object.max()) + 1 if body_count else 0
            self.object_free_count = group_sum(free.to(torch.float32), body_object, object_count)
            # bounds of the step scale that a step takes from the last step, [G, 2]
            radius = math.log(self.network.scale_carry_ratio)
            self.min_carry_log_scale = self.initial_log_scale - radius
            self.max_carry_log_scale = self.initial_log_scale + radius
            # body rotation in whose frame the history vectors are; any value serves an empty history
            self._rotation = torch.zeros(body_count, 4, dtype=torch.float32, device=device)
            self._rotation[:, 3] = 1.0
            self._direction = torch.zeros(body_count, 6, dtype=torch.float32, device=device)

    def _start_step(self) -> None:
        """Apply ``history_at_step_start``, then bring a carried step scale back into its bounds."""
        self._apply_history_option()
        self.log_scale.copy_(torch.clamp(self.log_scale, self.min_carry_log_scale, self.max_carry_log_scale))

    def _transport_history(self, rotation: Tensor) -> None:
        """Express every stored vector in the body frame of ``rotation`` [N, 4]; it was in that of the rotation of
        the last call. A stored vector is fixed in the world, so the frame of a body that turned sees it turned
        back."""
        relative = quat_relative(rotation, self._rotation)
        for value in (self.last_gradient, self.last_update, self.older):
            if value is not None:
                vectors = value.reshape(value.shape[0], -1, 3)
                turned = quat_rotate(
                    relative[:, None].expand(-1, vectors.shape[1], -1).reshape(-1, 4), vectors.reshape(-1, 3)
                )
                value.copy_(turned.reshape_as(value))
        self._rotation.copy_(rotation)

    def iterate(self, data: NeIOStateData, clear_history: bool) -> Tensor:
        """Return the update of the bodies [B, 6]: translation of the centre of mass [m], rotation vector [rad],
        world frame."""
        if clear_history:
            self._start_step()
        graph = self.graph
        rotation = data.body_q[:, 3:7]
        self._transport_history(rotation)
        gradient = -torch.cat(
            (quat_rotate_inv(rotation, data.body_forces), quat_rotate_inv(rotation, data.body_torques)), -1
        )
        gradient = gradient.masked_fill(self.kinematic[:, None], 0.0)  # +gradient with respect to a body-frame step
        rms = object_rms(gradient, self.body_object, self.object_free_count)
        features = history_features(gradient, self.last_gradient, self.last_update, self.older, rms)
        features = features.masked_fill(self.kinematic[:, None], 0.0)
        direction, self._new_log_scale = self._network(features)
        direction = direction.masked_fill(self.kinematic[:, None], 0.0)
        self._scale = self._new_log_scale.exp()[graph.group].repeat_interleave(3, dim=-1)  # [m] x 3, [rad] x 3
        step = self._scale * direction
        self._gradient = gradient
        self._direction = direction  # the history keeps it exactly, with no round trip through the world frame
        self._proposed = torch.cat((quat_rotate(rotation, step[:, :3]), quat_rotate(rotation, step[:, 3:])), -1)
        return self._proposed

    def commit(self, applied: Tensor) -> None:
        """Store the gradient and the direction of the applied update in the history, in the body frame of this
        iteration."""
        # A body whose update the solver applied unchanged keeps the exact direction of the network. Where the
        # solver shortened the update, the stored direction is the applied step divided by the step scale.
        rotation = self._rotation
        changed = (applied != self._proposed).any(dim=1, keepdim=True)
        converted = torch.cat(
            (quat_rotate_inv(rotation, applied[:, :3]), quat_rotate_inv(rotation, applied[:, 3:])), -1
        )
        direction = torch.where(changed, converted / self._scale, self._direction)
        self._store_history(self._gradient, direction, self._proposed)


def _check_closed_settings(path: Any, settings: dict[str, Any], supported: dict[str, tuple]) -> None:
    """Raise ``ValueError`` when ``settings`` lack a constructor argument of the network, hold another key, or hold
    a value outside ``supported``."""
    expected = {
        "input_size",
        "width",
        "vector_size",
        "scale_size",
        "depth",
        "initial_scale",
        "history_window",
        "initial_rotational_scale",
        "scale_carry_ratio",
    }
    if set(settings) != expected:
        different = sorted(set(settings) ^ expected)
        raise ValueError(f"{path}: the network settings differ from the arguments of NeIONetwork in {different}")
    for key, values in supported.items():
        value = settings[key]
        if not any(type(value) is type(option) and value == option for option in values):
            raise ValueError(f"{path}: network setting {key} = {value!r}; this optimizer supports {values}")
    if not (isinstance(settings["initial_scale"], float) and settings["initial_scale"] > 0.0):
        raise ValueError(f"{path}: initial_scale = {settings['initial_scale']!r}; it must be a positive number")
