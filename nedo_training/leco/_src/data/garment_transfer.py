"""Offline conversion of garment templates to the matching SMPL body."""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
import trimesh

from ._smpl import _model
from ..geometry.body_contact import BodyContactQuery


def _body_translation(source, target):
    shift = (target.amin(0) + target.amax(0) - source.amin(0) - source.amax(0)) / 2
    tree = cKDTree(target.numpy())
    for _ in range(30):
        _, indices = tree.query((source + shift).numpy())
        delta = (target[indices] - source - shift).median(0).values
        shift += delta
        if delta.norm() < 1e-7:
            break
    return shift


def smpl_weights(weights):
    """Keep body joints; merge facial and finger influences into head and hands."""
    if weights.ndim != 2 or weights.shape[1] != 55:
        raise ValueError("source skinning weights must contain 55 SMPL-X joints")
    result = weights.new_zeros((len(weights), 24))
    result[:, :22] = weights[:, :22]
    result[:, 15] += weights[:, 22:25].sum(1)
    result[:, 22] = weights[:, 25:40].sum(1)
    result[:, 23] = weights[:, 40:55].sum(1)
    return result / result.sum(1, keepdim=True)


@torch.no_grad()
def transfer_smplx(raw, canonical_root, model_path, clearance):
    """Fit rest geometry and transfer body shape/pose fields once during preparation.

    This is an approximate rebind, not an exact conversion of SMPL-X animation.
    Connectivity, pin labels, and the source body-joint weight distribution remain
    unchanged. Rest and skinning templates receive the same vertex displacement.
    """
    model = _model(Path(model_path).resolve(), raw["gender"])
    source = trimesh.load(Path(canonical_root) / f"smplx_{raw['gender']}.obj", process=False)
    source_body = torch.as_tensor(np.asarray(source.vertices).copy(), dtype=torch.float32)
    source_faces = torch.as_tensor(np.asarray(source.faces).copy(), dtype=torch.long)
    target_body = model["v_template"]
    shift = _body_translation(source_body, target_body)
    template = torch.as_tensor(np.asarray(raw["lbs"]["v"]).copy()).float() + shift
    source_query = BodyContactQuery(source_faces.cuda())
    target_query = BodyContactQuery(model["faces"].cuda())
    old = source_query.query(template.cuda(), (source_body + shift).cuda())
    target = target_query.query(template.cuda(), target_body.cuda())
    fitted = (target.points + old.clearance.clamp_min(clearance)[:, None] * target.outward_normals).cpu()
    contact = target_query.query(fitted.cuda(), target_body.cuda())
    indices = model["faces"][contact.face_ids.cpu()]
    barycentric = contact.barycentric.cpu()[..., None, None]
    shape = (model["shapedirs"][indices] * barycentric).sum(1)
    body_pose = model["posedirs"].reshape(207, -1, 3).permute(1, 2, 0)
    pose = (body_pose[indices] * barycentric).sum(1).permute(2, 0, 1).reshape(207, -1)
    weights = smpl_weights(torch.as_tensor(np.asarray(raw["lbs"]["lbs_weights"]).copy()).float())
    rest = torch.as_tensor(np.asarray(raw["rest_pos"]).copy()).float() + shift + fitted - template
    return dict(raw, rest_pos=rest, model_type="smpl",
                lbs=dict(v=fitted, shapedirs=shape, posedirs=pose, lbs_weights=weights))
