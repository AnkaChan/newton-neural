"""Read prescribed validation inputs without loading reference cloth trajectories."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def place_panels(rest, initial, components):
    """Rigidly place material panels near their initial positions; preserve rest metrics."""
    result = np.empty_like(rest)
    for component in np.unique(components):
        ids = np.flatnonzero(components == component)
        source, target = rest[ids], initial[ids]
        centered = source - source.mean(0)
        left, _, right = np.linalg.svd(centered.T @ (target - target.mean(0)))
        rotation = right.T @ left.T
        if np.linalg.det(rotation) < 0:
            right[-1] *= -1
            rotation = right.T @ left.T
        result[ids] = centered @ rotation.T + target.mean(0)
    return result


def attachment_targets(body, ids, barycentric, offsets):
    triangles = body[ids]
    first = F.normalize(triangles[:, 1] - triangles[:, 0], dim=-1)
    normal = F.normalize(torch.linalg.cross(first, triangles[:, 2] - triangles[:, 0]), dim=-1)
    basis = torch.stack((first, torch.linalg.cross(normal, first), normal), dim=-1)
    return (triangles * barycentric[..., None]).sum(1) + (basis @ offsets[..., None]).squeeze(-1)


class ValidationCase:
    def __init__(self, path, device='cuda'):
        path = Path(path)
        def tensor(value, dtype=torch.float32):
            return torch.as_tensor(np.array(value, copy=True), dtype=dtype, device=device)
        with np.load(path / 'garment/geometry.npz') as g, np.load(path / 'initial/cloth.npz') as x:
            self.positions, self.velocity = tensor(x['cloth_positions']), tensor(x['cloth_velocities'])
            sewn = 'stitch_indices' in g and g['stitch_indices'].size > 0
            self.rest = tensor(place_panels(g['rest'], x['cloth_positions'], g['component_id']) if sewn else g['rest'])
            self.source_rest = tensor(g['rest'])
            self.faces = tensor(g['triangles'], torch.long)
            self.components = g['component_id'].copy()
            self.component_names = g['component_names'].tolist()
            self.stitch_indices = tensor(g['stitch_indices'] if sewn else np.empty((0, 3)), torch.long)
            self.stitch_ratios = tensor(g['stitch_ratio'] if sewn else np.empty(0))
            body = np.load(path / 'body_sequence/vertices.npy')
            with np.load(path / 'initial/body.npz') as initial:
                np.testing.assert_allclose(body[0], initial['body_positions'])
            self.bodies = tensor(body)
            self.body_faces = tensor(g['body_triangles'], torch.long)
            self.body_faces_without_hands = (tensor(g['body_triangles_without_hands'], torch.long)
                                            if 'body_triangles_without_hands' in g else None)
        self.times = np.load(path / 'body_sequence/timestamps.npy')
        if len(self.times) != len(self.bodies) or not np.all(np.diff(self.times) > 0):
            raise ValueError('body timestamps must be strictly increasing and match the frames')
        with np.load(path / 'garment/attachments.npz') as a:
            self.attachment_ids = tensor(a['cloth_vertex_ids'], torch.long)
            self.attachment_body_ids = tensor(a['body_vertex_ids'], torch.long)
            self.attachment_barycentric = tensor(a['barycentric'])
            self.attachment_offsets = tensor(a['local_offset'])

    def body_at(self, time):
        time = self.times[0] + time
        index = min(max(int(np.searchsorted(self.times, time, side='right')) - 1, 0), len(self.times) - 2)
        fraction = float((time - self.times[index]) / (self.times[index + 1] - self.times[index]))
        if not -1e-7 <= fraction <= 1 + 1e-7:
            raise ValueError('requested time lies outside the prescribed body motion')
        return torch.lerp(self.bodies[index], self.bodies[index + 1], fraction)

    def targets(self, body):
        return attachment_targets(body, self.attachment_body_ids, self.attachment_barycentric, self.attachment_offsets)
