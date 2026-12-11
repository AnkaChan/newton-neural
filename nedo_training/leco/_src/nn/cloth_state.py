"""Cloth-state node inputs for the feature ablation."""

import torch
from torch import nn
import warp as wp

from ..geometry.collision_kernels import _warp_stream


@wp.kernel
def _accumulate_normals(x: wp.array[wp.vec3], faces: wp.array2d[wp.int64],
                        normals: wp.array[wp.vec3]):
    face = wp.tid()
    a, b, c = faces[face, 0], faces[face, 1], faces[face, 2]
    normal = wp.cross(x[b] - x[a], x[c] - x[a])
    wp.atomic_add(normals, a, normal)
    wp.atomic_add(normals, b, normal)
    wp.atomic_add(normals, c, normal)


@wp.kernel
def _state_inputs(x: wp.array[wp.vec3], previous: wp.array[wp.vec3],
                  normals: wp.array[wp.vec3], mass: wp.array[float],
                  pinned: wp.array[wp.bool], dt: float, material: wp.vec3,
                  output: wp.array2d[float]):
    i = wp.tid()
    displacement = x[i] - previous[i]
    normal = normals[i] / wp.max(wp.length(normals[i]), 1.0e-12)
    for axis in range(3):
        output[i, axis] = displacement[axis]
        output[i, axis + 3] = normal[axis]
        output[i, axis + 8] = material[axis]
    output[i, 6] = dt
    output[i, 7] = wp.log(mass[i])
    output[i, 11] = float(pinned[i])


@torch.no_grad()
def cloth_state_inputs(model, positions, previous):
    """Trial frame displacement, area-weighted normals, dt, log mass, material, pin.

    Displacement is in metres per step, not metres per second. It is evaluated
    at the current optimization candidate relative to the last committed frame.
    """
    normals = torch.zeros_like(positions)
    result = positions.new_empty((len(positions), 12))
    x, old, normal = [wp.from_torch(t, dtype=wp.vec3) for t in (positions, previous, normals)]
    stream = _warp_stream(positions.device)
    wp.launch(_accumulate_normals, len(model.faces),
              inputs=[x, wp.from_torch(model.faces), normal], stream=stream)
    material = model.material
    wp.launch(_state_inputs, len(positions), inputs=[x, old, normal,
        wp.from_torch(model.vertex_mass), wp.from_torch(model.pinned), model.config.timestep,
        wp.vec3(material.edge_ke, material.tri_ke, material.tri_ka), wp.from_torch(result)], stream=stream)
    return result


class ClothStateFeatures(nn.Module):
    """12 channels: displacement, pin, normal, dt, log mass, material.

    Statistics cover cloth nodes only and are accumulated during training,
    then frozen during inference. Material channels use fixed feature ranges.
    """

    def __init__(self, material_ranges):
        super().__init__()
        names = ("edge_ke", "tri_ke", "tri_ka")
        if material_ranges is None or set(material_ranges) != set(names):
            raise ValueError("cloth-state features require edge_ke, tri_ke and tri_ka feature ranges")
        bounds = torch.tensor([material_ranges[name] for name in names], dtype=torch.float64)
        if bounds.shape != (3, 2) or not bool(torch.isfinite(bounds).all() and (bounds > 0).all()
                                              and (bounds[:, 1] > bounds[:, 0]).all()):
            raise ValueError("feature material ranges must be finite, positive and increasing")
        bounds[:2] = bounds[:2].log()
        self.register_buffer("material_lower", bounds[:, 0].clone())
        self.register_buffer("material_span", bounds[:, 1] - bounds[:, 0])
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))
        self.register_buffer("accumulations", torch.zeros((), dtype=torch.int64))
        self.register_buffer("total", torch.zeros(9, dtype=torch.float64))
        self.register_buffer("total_squared", torch.zeros(9, dtype=torch.float64))

    def _apply(self, fn, recurse=True):
        # Network FP16 must not overflow or round the accumulated statistics.
        buffers = self._buffers.copy()
        super()._apply(fn, recurse)
        self._buffers.update({name: value.to(device=self._buffers[name].device)
                              for name, value in buffers.items()})
        return self

    def forward(self, inputs):
        features = torch.cat((inputs[:, :3], inputs[:, 11:12], inputs[:, 3:8]), -1)
        if self.training:
            with torch.no_grad():
                value = features.detach().double()
                active = self.accumulations < 1_000_000
                self.count.add_(len(inputs) * active)
                self.accumulations.add_(active)
                self.total.add_(value.sum(0) * active)
                self.total_squared.add_(value.square().sum(0) * active)
        count = self.count.clamp_min(1)
        mean = self.total / count
        std = (self.total_squared / count - mean.square()).clamp_min(0).sqrt().clamp_min(1e-8)
        normalized = ((features.double() - mean) / std).float()
        material = torch.cat((inputs[:, 8:10].double().log(), inputs[:, 10:11].double()), -1)
        material = ((material - self.material_lower) / self.material_span).float()
        return torch.cat((normalized, material), -1)
