"""Kinematic gripper and hand assets for the NeDO deformable training scenes.

Each asset is one ``<name>.npz`` file next to this module. This module needs
only numpy. Torch is optional: if the grasp parameter ``u`` (or ``q``) is a
torch tensor, the result is a torch tensor on the same device.

Conventions
-----------
* Units are metres and radians.
* A gripper is a tree of links. Link 0 is the root. A parent always has a
  smaller index than its children.
* ``vertices`` are in link-local frames. ``vertex_link[v]`` is the link of
  vertex ``v``. The faces of one link form one closed, watertight surface with
  outward normals (counter-clockwise winding seen from outside).
* Link frame: ``T_link = T_parent @ joint_origin[link] @ motion(q[link])``.
  ``motion`` is a rotation about ``joint_axis`` (revolute), a translation
  along ``joint_axis`` (prismatic), or the identity (fixed). The axis is given
  in the link frame.
* ``q`` has one value per link (the joint between the link and its parent).
  It is 0 for the root and for fixed joints.
* Grasp motion: ``q(u) = (1 - u) * q_open + u * q_closed`` with ``u`` in
  [0, 1]. ``u = 0`` is open. ``u = 1`` closes the fingertips to a small
  positive gap (``closed_gap_m``).
* Fingertip gap: the smallest distance between the two tip regions. A tip
  region is the part of a fingertip within 15 mm of its pad centre. A pad
  centre is the surface point closest to the pinch point at ``u = 1``; it
  moves with its link (``pad_link``, ``pad_point``). ``opening_m`` is the
  gap at ``u = 0`` and ``closed_gap_m`` the gap at ``u = 1``. ``gap_table``
  lists the gap for 41 values of ``u``.

Example
-------
>>> import grippers
>>> g = grippers.load("franka_hand")
>>> world = grippers.vertices(g, 0.5)                 # [V, 3]
>>> frames = grippers.vertices(g, [0.0, 0.5, 1.0])    # [3, V, 3]
>>> root = grippers.root_from_tool(g, tool_world)     # place the pinch point
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = [
    "GripperAsset",
    "asset_path",
    "gap_at",
    "joint_values",
    "link_transforms",
    "load",
    "names",
    "root_from_tool",
    "tool_transform",
    "u_for_gap",
    "vertices",
]

ASSET_DIR = Path(__file__).resolve().parent
JOINT_FIXED, JOINT_REVOLUTE, JOINT_PRISMATIC = 0, 1, 2


@dataclass
class GripperAsset:
    """One gripper. Array shapes use V vertices, F faces and L links."""

    name: str
    vertices: np.ndarray  # [V, 3] float32, link-local, metres
    faces: np.ndarray  # [F, 3] int32
    vertex_link: np.ndarray  # [V] int32
    link_names: list[str]
    link_parent: np.ndarray  # [L] int32, -1 for the root
    joint_origin: np.ndarray  # [L, 4, 4] parent-to-link transform at joint value 0
    joint_type: np.ndarray  # [L] 0 fixed, 1 revolute, 2 prismatic
    joint_axis: np.ndarray  # [L, 3]
    joint_lower: np.ndarray  # [L]
    joint_upper: np.ndarray  # [L]
    q_open: np.ndarray  # [L]
    q_closed: np.ndarray  # [L]
    tool: np.ndarray  # [4, 4] in the root-link frame
    opening_m: float  # fingertip gap at u = 0
    closed_gap_m: float  # fingertip gap at u = 1
    link_finger: np.ndarray  # [L] finger group of each link, -1 for the palm/base
    pinch_links: np.ndarray  # [2, K] link indices of the two fingertip groups, -1 padded
    pad_link: np.ndarray  # [2] link of the pad centre of each fingertip group
    pad_point: np.ndarray  # [2, 3] pad centres in link-local coordinates
    gap_table: np.ndarray  # [K, 3] rows (u, fingertip gap [m], smallest distance between the fingertip groups [m])
    tool_protrusion_m: float  # most that any vertex passes the pinch point along tool z, u in [0, 1]
    meta: dict = field(default_factory=dict)

    @property
    def num_links(self) -> int:
        return len(self.link_names)

    @property
    def face_link(self) -> np.ndarray:
        """Link index of each face [F]."""
        return self.vertex_link[self.faces[:, 0]]


def names() -> list[str]:
    """Names of all assets in this directory."""
    return sorted(p.stem for p in ASSET_DIR.glob("*.npz"))


def asset_path(name: str) -> Path:
    """Path of ``<name>.npz`` in this directory; a path to an .npz file is returned as it is."""
    path = Path(name)
    if path.suffix != ".npz":
        path = ASSET_DIR / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"No gripper asset {path}. Available: {names()}")
    return path


def load(name: str) -> GripperAsset:
    """Load ``<name>.npz`` from this directory (or from a path to an .npz file)."""
    path = asset_path(name)
    with np.load(path, allow_pickle=False) as data:
        d = {k: data[k] for k in data.files}
    return GripperAsset(
        name=path.stem,
        vertices=d["vertices"].astype(np.float32),
        faces=d["faces"].astype(np.int32),
        vertex_link=d["vertex_link"].astype(np.int32),
        link_names=[str(s) for s in d["link_names"]],
        link_parent=d["link_parent"].astype(np.int32),
        joint_origin=d["joint_origin"].astype(np.float64),
        joint_type=d["joint_type"].astype(np.int32),
        joint_axis=d["joint_axis"].astype(np.float64),
        joint_lower=d["joint_lower"].astype(np.float64),
        joint_upper=d["joint_upper"].astype(np.float64),
        q_open=d["q_open"].astype(np.float64),
        q_closed=d["q_closed"].astype(np.float64),
        tool=d["tool"].astype(np.float64),
        opening_m=float(d["opening_m"]),
        closed_gap_m=float(d["closed_gap_m"]),
        link_finger=d["link_finger"].astype(np.int32),
        pinch_links=d["pinch_links"].astype(np.int32),
        pad_link=d["pad_link"].astype(np.int32),
        pad_point=d["pad_point"].astype(np.float64),
        gap_table=d["gap_table"].astype(np.float64),
        tool_protrusion_m=float(d["tool_protrusion_m"]),
        meta=json.loads(str(d["meta"])),
    )


def _is_torch(x) -> bool:
    return type(x).__module__.split(".")[0] == "torch"


def _to_numpy(x):
    if _is_torch(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _like(result: np.ndarray, reference):
    """Return ``result`` as a torch tensor if ``reference`` is one."""
    if _is_torch(reference):
        import torch  # noqa: PLC0415 -- optional dependency

        dtype = reference.dtype if reference.is_floating_point() else torch.float32
        return torch.as_tensor(result, dtype=dtype, device=reference.device)
    return result


def joint_values(asset: GripperAsset, u):
    """Joint values ``q(u) = (1 - u) q_open + u q_closed``; shape ``u.shape + [L]``."""
    un = _to_numpy(u).astype(np.float64)[..., None]
    return _like((1.0 - un) * asset.q_open + un * asset.q_closed, u)


def _joint_motion(joint_type: int, axis: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Homogeneous joint motion for joint values ``q`` of any shape -> ``q.shape + [4, 4]``."""
    out = np.zeros(q.shape + (4, 4))
    out[..., :, :] = np.eye(4)
    if joint_type == JOINT_REVOLUTE:
        a = axis / np.linalg.norm(axis)
        k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
        s, c = np.sin(q)[..., None, None], np.cos(q)[..., None, None]
        out[..., :3, :3] = np.eye(3) + s * k + (1.0 - c) * (k @ k)
    elif joint_type == JOINT_PRISMATIC:
        out[..., :3, 3] = q[..., None] * (axis / np.linalg.norm(axis))
    return out


def link_transforms(asset: GripperAsset, q):
    """Forward kinematics: link-to-root transforms, shape ``q.shape[:-1] + [L, 4, 4]``.

    ``q`` has shape ``[..., L]`` (one joint value per link).
    """
    qn = _to_numpy(q).astype(np.float64)
    if qn.shape[-1] != asset.num_links:
        raise ValueError(f"q must have {asset.num_links} values in its last dimension")
    out = np.empty(qn.shape[:-1] + (asset.num_links, 4, 4))
    for i in range(asset.num_links):
        local = asset.joint_origin[i] @ _joint_motion(int(asset.joint_type[i]), asset.joint_axis[i], qn[..., i])
        parent = int(asset.link_parent[i])
        out[..., i, :, :] = local if parent < 0 else out[..., parent, :, :] @ local
    return _like(out, q)


def vertices(asset: GripperAsset, u, root_transform=None):
    """World vertex positions for grasp parameter ``u``.

    Args:
        asset: Loaded gripper.
        u: Scalar in [0, 1], or an array of any shape for a batch of frames.
        root_transform: World transform of the root link, ``[4, 4]`` or
            ``u.shape + [4, 4]``. Identity if omitted.

    Returns:
        ``[V, 3]`` for a scalar ``u``, else ``u.shape + [V, 3]`` (float32).
    """
    un = _to_numpy(u).astype(np.float64)
    transforms = link_transforms(asset, joint_values(asset, un))  # [..., L, 4, 4]
    if root_transform is not None:
        root = _to_numpy(root_transform).astype(np.float64)
        transforms = root[..., None, :, :] @ transforms
    per_vertex = transforms[..., asset.vertex_link, :, :]  # [..., V, 4, 4]
    local = asset.vertices.astype(np.float64)
    world = np.einsum("...vij,vj->...vi", per_vertex[..., :3, :3], local) + per_vertex[..., :3, 3]
    return _like(world.astype(np.float32), u)


def tool_transform(asset: GripperAsset, root_transform=None) -> np.ndarray:
    """World transform of the tool frame for a given root transform."""
    if root_transform is None:
        return asset.tool.copy()
    return _to_numpy(root_transform).astype(np.float64) @ asset.tool


def root_from_tool(asset: GripperAsset, tool_world) -> np.ndarray:
    """Root transform that puts the tool frame at ``tool_world`` (``[..., 4, 4]``)."""
    return _to_numpy(tool_world).astype(np.float64) @ np.linalg.inv(asset.tool)


def gap_at(asset: GripperAsset, u):
    """Fingertip gap [m] at grasp parameter ``u`` (linear interpolation of ``gap_table``)."""
    return _like(np.interp(_to_numpy(u), asset.gap_table[:, 0], asset.gap_table[:, 1]), u)


def u_for_gap(asset: GripperAsset, gap_m: float) -> float:
    """Smallest ``u`` at which the fingertip gap is at most ``gap_m`` (1.0 if it never is)."""
    table_u, table_gap = asset.gap_table[:, 0], asset.gap_table[:, 1]
    below = np.nonzero(table_gap <= gap_m)[0]
    if len(below) == 0:
        return 1.0
    i = int(below[0])
    if i == 0:
        return float(table_u[0])
    g0, g1 = table_gap[i - 1], table_gap[i]
    t = (g0 - gap_m) / max(g0 - g1, 1e-12)
    return float(table_u[i - 1] + t * (table_u[i] - table_u[i - 1]))
