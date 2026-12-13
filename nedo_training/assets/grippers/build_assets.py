"""Build the gripper assets (``<name>.npz``) from their source descriptions.

This script is needed only to regenerate the assets. For the grippers with a
source (A and B below) it needs extra packages (not needed at run time):

    pip install trimesh manifold3d fast-simplification h5py yourdfpy scipy scikit-image

Run:  python build_assets.py                 (all grippers)
      python build_assets.py franka_hand h1_hand_left
      python build_assets.py hand5_generic hand4_generic   (numpy only)

Sources (read-only)
-------------------
A. ``newton-assets`` (https://github.com/newton-physics/newton-assets) at the
   revision pinned by the collision-fidelity benchmark. The Newton cache
   (``~/.cache/newton`` or ``$NEWTON_CACHE_PATH``) is used if it holds that
   revision; otherwise the folder is downloaded from GitHub.
B. SuperDex (https://github.com/facebookresearch/project_superdex), from a
   local checkout given by ``$SUPERDEX_ROOT``.
C. No source: ``hand5_generic`` and ``hand4_generic`` are original procedural
   geometry (boxes and capsules). See "procedural hands" below. They need
   only numpy and skip the pipeline below.

Pipeline per gripper (sources A and B)
--------------------------------------
1. Read the kinematic tree and the collision geometry of every link.
2. Make one solid per link: boolean union of its collision shapes. A source
   mesh that is not watertight is replaced by the union of its closed
   components, else by its closed voxel envelope, else by its convex hull.
3. Merge links joined by fixed joints when the union is one component.
4. Simplify every link to its share of the triangle budget.
5. Design the one-parameter grasp motion and the tool frame.
6. Write the .npz file.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check as geo  # noqa: E402
import grippers  # noqa: E402

NEWTON_ASSETS_URL = "https://github.com/newton-physics/newton-assets"
NEWTON_ASSETS_REVISION = "f8fb7abcbeba2318814a74f3eeb02780ad7925d6"  # asv/collision_fidelity/asset_paths.py
SUPERDEX_URL = "https://github.com/facebookresearch/project_superdex"
SUPERDEX_ROOT = Path(os.environ.get("SUPERDEX_ROOT", "SUPERDEX_ROOT-is-not-set"))   # a checkout of project_superdex
TRIANGLE_BUDGET = 3900
CLOSED_GAP = 5.0e-4  # [m] fingertip gap at u = 1
FIXED, REVOLUTE, PRISMATIC = 0, 1, 2


# ----------------------------------------------------------------------------
# small math helpers
# ----------------------------------------------------------------------------
def rpy_matrix(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def quat_xyzw_matrix(q):
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def transform(rotation=None, translation=None):
    t = np.eye(4)
    if rotation is not None:
        t[:3, :3] = rotation
    if translation is not None:
        t[:3, 3] = translation
    return t


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------
# solids (manifold3d)
# ----------------------------------------------------------------------------
def _m3d():
    import manifold3d  # noqa: PLC0415

    return manifold3d


def solid_from_arrays(vertices, faces):
    m3d = _m3d()
    mesh = m3d.Mesh(vert_properties=np.asarray(vertices, dtype=np.float32), tri_verts=np.asarray(faces, dtype=np.uint32))
    try:
        return m3d.Manifold(mesh)
    except Exception:  # noqa: BLE001 -- "Not manifold": the caller sees an empty solid (solid_ok is False)
        return m3d.Manifold()


def solid_ok(solid):
    return solid.status() == _m3d().Error.NoError and not solid.is_empty() and solid.volume() > 0


def solid_arrays(solid):
    mesh = solid.to_mesh()
    return np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3], np.asarray(mesh.tri_verts, dtype=np.int64)


def solid_transform(solid, matrix):
    return solid.transform(np.asarray(matrix, dtype=np.float64)[:3, :4])


def solid_union(solids):
    m3d = _m3d()
    solids = [s for s in solids if s is not None]
    if not solids:
        return None
    if len(solids) == 1:
        return solids[0]
    return m3d.Manifold.batch_boolean(solids, m3d.OpType.Add)


def solid_hull(points):
    return _m3d().Manifold.hull_points(np.asarray(points, dtype=np.float64))


def voxel_envelope(vertices, faces, close=2.0e-3):
    """Closed outer envelope of any triangle mesh (it need not be watertight).

    The surface is sampled into a voxel grid (pitch 0.5 to 1 mm), gaps narrower than
    ``close`` are closed, inner voids are filled, and marching cubes extracts the outer
    surface. The envelope lies about half a voxel outside the source surface.
    """
    import trimesh  # noqa: PLC0415
    from scipy import ndimage  # noqa: PLC0415
    from skimage import measure  # noqa: PLC0415

    vertices = np.asarray(vertices, dtype=np.float64)
    lo, hi = vertices.min(0), vertices.max(0)
    pitch = float(np.clip((hi - lo).max() / 90.0, 5.0e-4, 1.0e-3))
    radius = int(round(close / pitch))
    pad = radius + 3
    origin = lo - pad * pitch
    shape = np.ceil((hi - lo) / pitch).astype(int) + 2 * pad + 1
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    points = mesh.sample(int(mesh.area / (pitch * pitch) * 12) + 1000, seed=0)
    index = np.floor((points - origin) / pitch).astype(int)
    occupied = np.zeros(shape, dtype=bool)
    occupied[index[:, 0], index[:, 1], index[:, 2]] = True
    ball = ndimage.generate_binary_structure(3, 1)
    occupied = ndimage.binary_dilation(occupied, ball, iterations=radius)
    occupied = ndimage.binary_fill_holes(occupied)
    occupied = ndimage.binary_erosion(occupied, ball, iterations=radius)
    labels, count = ndimage.label(occupied)
    if count > 1:  # keep the largest piece
        sizes = ndimage.sum(occupied, labels, range(1, count + 1))
        occupied = labels == (1 + int(np.argmax(sizes)))
    field = ndimage.gaussian_filter(occupied.astype(np.float32), 0.8)
    verts, tris, _, _ = measure.marching_cubes(field, 0.5)
    solid = solid_from_arrays(origin + (verts + 0.5) * pitch, tris[:, ::-1])
    if not solid_ok(solid):
        return None, pitch
    pieces = solid.decompose()
    if len(pieces) > 1:
        solid = max(pieces, key=lambda piece: piece.volume())
    return solid, pitch


def solid_from_trimesh(mesh, label, notes):
    """Closed solid for a source mesh.

    A watertight mesh is used as it is. For a mesh that is not watertight: the union of its
    closed components if they carry the whole shape, else its voxel envelope, else its hull.
    """
    import trimesh  # noqa: PLC0415

    mesh = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), process=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    if mesh.is_watertight and mesh.is_winding_consistent:
        if mesh.volume < 0:
            mesh.invert()
        solid = solid_from_arrays(mesh.vertices, mesh.faces)
        if solid_ok(solid):
            return solid
    hull = solid_hull(mesh.vertices)
    parts = mesh.split(only_watertight=True)
    if 0 < len(parts) <= 64:
        solids = []
        for part in parts:
            if part.volume < 0:
                part.invert()
            s = solid_from_arrays(part.vertices, part.faces)
            if solid_ok(s):
                solids.append(s)
        if solids:
            union = solid_union(solids)
            lo, hi = np.asarray(union.bounding_box()).reshape(2, 3)
            if np.allclose(lo, mesh.bounds[0], atol=1e-3) and np.allclose(hi, mesh.bounds[1], atol=1e-3):
                if len(union.decompose()) == 1:
                    notes.append(f"{label}: source mesh not watertight; used the union of its {len(solids)} closed components")
                    return union
    envelope, pitch = voxel_envelope(mesh.vertices, mesh.faces)
    if envelope is not None:
        lo, hi = np.asarray(envelope.bounding_box()).reshape(2, 3)
        if np.abs(lo - mesh.bounds[0]).max() < 2e-3 and np.abs(hi - mesh.bounds[1]).max() < 2e-3:
            notes.append(
                f"{label}: source mesh not watertight; replaced by its closed voxel envelope "
                f"(pitch {pitch * 1e3:.1f} mm, volume {envelope.volume() / hull.volume():.2f} of the convex hull)"
            )
            return envelope
    notes.append(f"{label}: source mesh not watertight; replaced by its convex hull")
    return hull


def _valid_candidate(candidate, volume, lo, hi):
    """A simplified solid is accepted if it is one closed component close to the original."""
    if not solid_ok(candidate) or len(candidate.decompose()) != 1:
        return False
    vertices, faces = solid_arrays(candidate)
    closed, components, _ = geo.closed_report(vertices.astype(np.float32).astype(np.float64), faces)
    if not closed or components != 1:
        return False
    if abs(candidate.volume() - volume) > 0.06 * volume:
        return False
    return np.abs(vertices.min(0) - lo).max() <= 1.5e-3 and np.abs(vertices.max(0) - hi).max() <= 1.5e-3


def simplify_solid(solid, target, label, notes):
    """Reduce a solid to about ``target`` triangles and keep it one closed component.

    Order of methods: quadric decimation (fast-simplification; manifold3d repairs pinched
    edges), then tolerance-bounded edge collapse (manifold3d), then the decimated voxel
    envelope, then the convex hull.
    """
    import fast_simplification  # noqa: PLC0415

    if solid.num_tri() <= target:
        return solid
    vertices, faces = solid_arrays(solid)
    volume = solid.volume()
    lo, hi = vertices.min(0), vertices.max(0)
    for aggressiveness in (5, 3, 7):
        try:
            v2, f2 = fast_simplification.simplify(
                vertices.astype(np.float32), faces.astype(np.int32), target_count=target, agg=aggressiveness
            )
            candidate = solid_from_arrays(v2, f2)
        except Exception:  # noqa: BLE001
            continue
        if candidate.num_tri() <= 1.15 * target and _valid_candidate(candidate, volume, lo, hi):
            return candidate
    low, high, best = 1e-5, 8e-3, None
    for _ in range(18):  # bisection on the collapse tolerance
        mid = np.sqrt(low * high)
        candidate = solid.simplify(mid)
        if candidate.num_tri() <= target:
            high = mid
            if _valid_candidate(candidate, volume, lo, hi):
                best = candidate
        else:
            low = mid
    if best is not None:
        notes.append(f"{label}: simplified by tolerance-bounded edge collapse ({best.num_tri()} triangles)")
        return best
    hull = solid_hull(vertices)
    envelope, pitch = voxel_envelope(vertices, faces)
    if envelope is not None:
        ev, ef = solid_arrays(envelope)
        best = None  # (bounding-box error, candidate)
        for factor in (1.0, 1.3, 1.7):
            for aggressiveness in (5, 3, 7):
                v2, f2 = fast_simplification.simplify(
                    ev.astype(np.float32), ef.astype(np.int32), target_count=int(target * factor), agg=aggressiveness
                )
                candidate = solid_from_arrays(v2, f2)
                if not solid_ok(candidate) or candidate.num_tri() > 1.15 * target * factor or len(candidate.decompose()) != 1:
                    continue
                cv, cf = solid_arrays(candidate)
                closed, components, _ = geo.closed_report(cv.astype(np.float32).astype(np.float64), cf)
                if not closed or components != 1:
                    continue
                if not 0.9 * volume <= candidate.volume() <= 1.05 * hull.volume():
                    continue
                error = max(np.abs(cv.min(0) - lo).max(), np.abs(cv.max(0) - hi).max())
                if best is None or error < best[0] - 2e-4:
                    best = (error, candidate)
            if best is not None and best[0] <= 1.5e-3:
                break
        if best is not None and best[0] <= 2.2e-3:
            candidate = best[1]
            notes.append(
                f"{label}: too detailed for direct decimation (genus {solid.genus()}); replaced by its closed voxel "
                f"envelope (pitch {pitch * 1e3:.1f} mm), decimated to {candidate.num_tri()} triangles, "
                f"volume {candidate.volume() / volume:.2f} of the source solid"
            )
            return candidate
    if hull.num_tri() > target:
        hv, hf = solid_arrays(hull)
        v2, _ = fast_simplification.simplify(hv.astype(np.float32), hf.astype(np.int32), target_count=target)
        hull = solid_hull(v2)
    notes.append(f"{label}: decimation did not stay watertight; replaced by its convex hull ({hull.num_tri()} triangles)")
    return hull


# ----------------------------------------------------------------------------
# kinematic model used while building
# ----------------------------------------------------------------------------
@dataclass
class Link:
    name: str
    parent: int
    origin: np.ndarray
    jtype: int = FIXED
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    lower: float = 0.0
    upper: float = 0.0
    joint_name: str = ""
    mimic: tuple | None = None  # (master link name, multiplier, offset)
    solid: object = None
    mesh: tuple | None = None  # (vertices, faces) of a procedural link; used instead of ``solid``
    raw_points: np.ndarray | None = None  # source collision vertices, link frame
    ref_bounds: np.ndarray | None = None  # [2,3] source bounds at q=0, root frame
    merged: list = field(default_factory=list)


@dataclass
class Model:
    name: str
    links: list
    notes: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    loops: list = field(default_factory=list)  # closed loops: (link a, point in a, link b, point in b)

    def index(self, name):
        for i, link in enumerate(self.links):
            if link.name == name or name in link.merged:
                return i
        raise KeyError(name)

    def as_asset(self):
        """Light GripperAsset view for FK through grippers.py (no mesh)."""
        n = len(self.links)
        return grippers.GripperAsset(
            name=self.name,
            vertices=np.zeros((0, 3), np.float32),
            faces=np.zeros((0, 3), np.int32),
            vertex_link=np.zeros(0, np.int32),
            link_names=[link.name for link in self.links],
            link_parent=np.array([link.parent for link in self.links], np.int32),
            joint_origin=np.stack([link.origin for link in self.links]),
            joint_type=np.array([link.jtype for link in self.links], np.int32),
            joint_axis=np.stack([link.axis for link in self.links]),
            joint_lower=np.array([link.lower for link in self.links]),
            joint_upper=np.array([link.upper for link in self.links]),
            q_open=np.zeros(n),
            q_closed=np.zeros(n),
            tool=np.eye(4),
            opening_m=0.0,
            closed_gap_m=0.0,
            link_finger=np.zeros(n, np.int32),
            pinch_links=np.zeros((2, 1), np.int32),
            pad_link=np.zeros(2, np.int32),
            pad_point=np.zeros((2, 3)),
            gap_table=np.zeros((2, 3)),
            tool_protrusion_m=0.0,
        )

    def fk(self, q):
        return grippers.link_transforms(self.as_asset(), np.asarray(q, dtype=float))

    def q_from(self, values, base=None):
        """Joint vector from {link or joint name: value}; mimic joints follow their master."""
        q = np.zeros(len(self.links)) if base is None else np.array(base, dtype=float)
        by_joint = {link.joint_name: i for i, link in enumerate(self.links) if link.joint_name}
        for key, value in values.items():
            i = by_joint[key] if key in by_joint else self.index(key)
            if self.links[i].jtype == FIXED:
                raise ValueError(f"{key} is a fixed joint")
            q[i] = value
        for i, link in enumerate(self.links):
            if link.mimic is not None:
                master, multiplier, offset = link.mimic
                q[i] = multiplier * q[self.index(master)] + offset
        return q

    def world_solids(self, q):
        transforms = self.fk(q)
        return [solid_transform(link.solid, transforms[i]) for i, link in enumerate(self.links)]


# ----------------------------------------------------------------------------
# source A: URDF from newton-assets
# ----------------------------------------------------------------------------
def newton_asset_path(folder):
    """Folder of newton-assets at the pinned revision: Newton cache first, GitHub otherwise."""
    cache = Path(os.environ.get("NEWTON_CACHE_PATH", Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "newton"))
    hits = sorted(cache.glob(f"newton-assets_{folder}_*_{NEWTON_ASSETS_REVISION[:8]}/{folder}"))
    if hits:
        return hits[0]
    target = Path(os.environ.get("GRIPPER_BUILD_CACHE", Path.home() / ".cache/nedo-gripper-build")) / NEWTON_ASSETS_REVISION[:8]
    if not (target / folder).exists():
        target.mkdir(parents=True, exist_ok=True)
        run = lambda *args: subprocess.run(args, cwd=target, check=True, capture_output=True)  # noqa: E731
        if not (target / ".git").exists():
            run("git", "init", "-q")
            run("git", "remote", "add", "origin", NEWTON_ASSETS_URL + ".git")
            run("git", "config", "core.sparseCheckout", "true")
        with open(target / ".git/info/sparse-checkout", "a") as handle:
            handle.write(f"/{folder}/\n")
        run("git", "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", NEWTON_ASSETS_REVISION)
        run("git", "checkout", "-q", "FETCH_HEAD")
    return target / folder


def _urdf_origin(element):
    origin = element.find("origin") if element is not None else None
    if origin is None:
        return np.eye(4)
    xyz = [float(v) for v in origin.attrib.get("xyz", "0 0 0").split()]
    rpy = [float(v) for v in origin.attrib.get("rpy", "0 0 0").split()]
    return transform(rpy_matrix(rpy), xyz)


def load_urdf(name, urdf_path, root_link, resolve_mesh):
    """Subtree of a URDF below ``root_link`` with one solid per link (collision geometry)."""
    import trimesh  # noqa: PLC0415

    m3d = _m3d()
    source = ET.parse(urdf_path).getroot()
    link_elements = {e.attrib["name"]: e for e in source.findall("link")}
    joints = source.findall("joint")
    model = Model(name, [])
    order = [(root_link, -1, None)]
    while order:
        link_name, parent, joint = order.pop(0)
        link = Link(link_name, parent, np.eye(4))
        if joint is not None:
            link.origin = _urdf_origin(joint)
            link.joint_name = joint.attrib["name"]
            kind = joint.attrib["type"]
            if kind in ("revolute", "continuous", "prismatic"):
                link.jtype = PRISMATIC if kind == "prismatic" else REVOLUTE
                axis = joint.find("axis")
                link.axis = np.array([float(v) for v in (axis.attrib["xyz"] if axis is not None else "1 0 0").split()])
                link.axis = link.axis / np.linalg.norm(link.axis)
                limit = joint.find("limit")
                link.lower, link.upper = float(limit.attrib.get("lower", 0)), float(limit.attrib.get("upper", 0))
                mimic = joint.find("mimic")
                if mimic is not None:
                    master = next(j for j in joints if j.attrib["name"] == mimic.attrib["joint"])
                    link.mimic = (
                        master.find("child").attrib["link"],
                        float(mimic.attrib.get("multiplier", 1)),
                        float(mimic.attrib.get("offset", 0)),
                    )
            elif kind != "fixed":
                raise ValueError(f"Unsupported joint type {kind}")
        solids, points = [], []
        for k, collision in enumerate(link_elements[link_name].findall("collision")):
            local = _urdf_origin(collision)
            shape = next(iter(collision.find("geometry")))
            label = f"{link_name}[{k}]"
            if shape.tag == "box":
                size = [float(v) for v in shape.attrib["size"].split()]
                solid = m3d.Manifold.cube(size, center=True)
            elif shape.tag == "sphere":
                solid = m3d.Manifold.sphere(float(shape.attrib["radius"]), 24)
            elif shape.tag == "cylinder":
                solid = m3d.Manifold.cylinder(float(shape.attrib["length"]), float(shape.attrib["radius"]), circular_segments=24, center=True)
            elif shape.tag == "mesh":
                mesh = trimesh.load(resolve_mesh(shape.attrib["filename"]), force="mesh", process=False)
                scale = [float(v) for v in shape.attrib.get("scale", "1 1 1").split()]
                mesh.apply_scale(scale)
                solid = solid_from_trimesh(mesh, label, model.notes)
                points.append(np.asarray(mesh.vertices) @ local[:3, :3].T + local[:3, 3])
            else:
                raise ValueError(f"Unsupported collision shape {shape.tag}")
            solid = solid_transform(solid, local)
            if shape.tag != "mesh":
                points.append(solid_arrays(solid)[0])
            solids.append(solid)
        link.solid = solid_union(solids)
        link.raw_points = np.concatenate(points) if points else None
        index = len(model.links)
        model.links.append(link)
        for j in joints:
            if j.find("parent").attrib["link"] == link_name:
                order.append((j.find("child").attrib["link"], index, j))
    _urdf_reference(model, urdf_path, root_link)
    return model


def _urdf_reference(model, urdf_path, root_link):
    """Source layout at q = 0 and an FK cross-check at random q, both with yourdfpy."""
    import yourdfpy  # noqa: PLC0415

    urdf = yourdfpy.URDF.load(str(urdf_path), build_scene_graph=True, load_meshes=False, build_collision_scene_graph=False, load_collision_meshes=False)
    rng = np.random.default_rng(0)
    for trial in range(4):
        q = np.zeros(len(model.links))
        if trial:
            for i, link in enumerate(model.links):
                if link.jtype != FIXED and link.mimic is None:
                    q[i] = rng.uniform(link.lower, link.upper)
            q = model.q_from({}, base=q)
        cfg = {name: 0.0 for name in urdf.actuated_joint_names}
        for i, link in enumerate(model.links):
            if link.joint_name in cfg:
                cfg[link.joint_name] = q[i]
        urdf.update_cfg(cfg)
        ours = model.fk(q)
        for i, link in enumerate(model.links):
            theirs = urdf.get_transform(frame_to=link.name, frame_from=root_link)
            if not np.allclose(ours[i], theirs, atol=1e-6):
                raise AssertionError(f"FK mismatch against yourdfpy for {link.name} (trial {trial})")
            if trial == 0 and link.raw_points is not None:
                world = link.raw_points @ theirs[:3, :3].T + theirs[:3, 3]
                link.ref_bounds = np.stack([world.min(0), world.max(0)])


# ----------------------------------------------------------------------------
# source B: SuperDex .superdex_bot
# ----------------------------------------------------------------------------
def load_superdex(name, bot_path):
    """Read a SuperDex bot: JSON kinematic tree plus .mochi.h5 collision meshes.

    SuperDex convention (superdex_physics, mochi_structs.h):
    ``worldFromLink = worldFromParent * parentLinkFromJoint * jointMotion(q)``,
    quaternions are (x, y, z, w), a revolute joint turns about ``axis`` by q,
    and limits are ``dot(axis, minLimit)`` and ``dot(axis, maxLimit)``.
    """
    import h5py  # noqa: PLC0415
    import trimesh  # noqa: PLC0415

    bot_path = Path(bot_path)
    data = json.loads(bot_path.read_text())
    model = Model(name, [])
    world = []  # independent recursion for the reference layout at q = 0
    for i, (link_data, joint) in enumerate(zip(data["links"], data["joints"], strict=True)):
        if "parentJointFromLink" in link_data or "shapeScale" in link_data:
            raise ValueError("Unsupported SuperDex link field")
        parent = link_data.get("parentLink", -1)
        link = Link(link_data["name"], parent, np.eye(4), joint_name=joint["name"])
        if parent >= 0:
            frame = joint.get("parentLinkFromJoint", {})
            rotation = quat_xyzw_matrix(frame["rotation"]) if "rotation" in frame else np.eye(3)
            link.origin = transform(rotation, frame.get("translation", [0, 0, 0]))
            if joint["type"] in ("Revolute", "Prismatic"):
                link.jtype = REVOLUTE if joint["type"] == "Revolute" else PRISMATIC
                link.axis = np.asarray(joint["axis"], dtype=float)
                link.axis = link.axis / np.linalg.norm(link.axis)
                limits = [float(np.dot(link.axis, joint.get(key, [0, 0, 0]))) for key in ("minLimit", "maxLimit")]
                link.lower, link.upper = min(limits), max(limits)
                if "minLimit" not in joint:
                    link.lower, link.upper = -np.pi, np.pi  # passive joint of a closed loop
            elif joint["type"] != "Hard":
                raise ValueError(f"Unsupported SuperDex joint type {joint['type']}")
        elif joint["type"] != "Free":
            raise ValueError("Expected a free root joint")
        world.append(link.origin if parent < 0 else world[parent] @ link.origin)
        shape = link_data.get("shape")
        if shape is not None:
            with h5py.File(bot_path.parent / shape, "r") as handle:
                vertices = np.asarray(handle["mesh/coordinates"], dtype=np.float64)
                faces = np.asarray(handle["mesh/connectivity"], dtype=np.int64)
            local = transform(
                quat_xyzw_matrix(link_data["shapeRotation"]) if "shapeRotation" in link_data else None,
                link_data.get("shapeTranslation"),
            )
            vertices = vertices @ local[:3, :3].T + local[:3, 3]
            link.solid = solid_from_trimesh(trimesh.Trimesh(vertices, faces, process=False), link.name, model.notes)
            link.raw_points = vertices
            points = vertices @ world[i][:3, :3].T + world[i][:3, 3]
            link.ref_bounds = np.stack([points.min(0), points.max(0)])
        model.links.append(link)
    model.meta["superdex_cycles"] = data.get("cycles", [])
    return model


# ----------------------------------------------------------------------------
# model processing
# ----------------------------------------------------------------------------
def collapse_fixed(model, keep=()):
    """Merge links joined by fixed joints into their parent when the union is one component."""
    changed = True
    while changed:
        changed = False
        for i, link in enumerate(model.links):
            if link.parent < 0 or link.jtype != FIXED or link.name in keep:
                continue
            parent = model.links[link.parent]
            children = [c for c in model.links if c.parent == i]
            if link.solid is not None:
                moved = solid_transform(link.solid, link.origin)
                union = moved if parent.solid is None else parent.solid + moved
                if len(union.decompose()) != 1:
                    continue  # geometry does not touch the parent: keep it as its own link
                parent.solid = union
                bounds = [b for b in (parent.ref_bounds, link.ref_bounds) if b is not None]
                parent.ref_bounds = np.stack([np.min([b[0] for b in bounds], 0), np.max([b[1] for b in bounds], 0)])
            for child in children:
                child.origin = link.origin @ child.origin
                child.parent = link.parent
            parent.merged += [link.name, *link.merged]
            for other in model.links:
                if other.parent > i:
                    other.parent -= 1
            del model.links[i]
            changed = True
            break
    for link in model.links:
        if link.solid is None:
            raise ValueError(f"Link {link.name} has no collision geometry after merging")
    # topological order is preserved by construction; verify
    assert all(link.parent < i for i, link in enumerate(model.links))


def simplify_model(model, budget=TRIANGLE_BUDGET, minimum=40, boost=()):
    areas = np.array([link.solid.surface_area() for link in model.links])
    weight = np.sqrt(areas)
    for i, link in enumerate(model.links):
        if link.name in boost:
            weight[i] *= 1.6
    counts = np.array([link.solid.num_tri() for link in model.links])
    target = np.zeros(len(counts), dtype=int)
    free = np.ones(len(counts), dtype=bool)
    remaining = budget
    for _ in range(8):  # water-filling: links that need fewer triangles than their share keep them all
        share = remaining * weight / weight[free].sum()
        done = free & (counts <= np.maximum(share, minimum))
        if not done.any():
            break
        target[done] = counts[done]
        remaining -= counts[done].sum()
        free &= ~done
        if not free.any():
            break
    if free.any():
        share = remaining * weight / weight[free].sum()
        target[free] = np.maximum(share[free].astype(int), minimum)
    for i, link in enumerate(model.links):
        before = link.solid.num_tri()
        link.solid = simplify_solid(link.solid, int(target[i]), link.name, model.notes)
        link.tri_before = before


def finger_groups(model, rule=None):
    """Finger group of each link: -1 for the palm (root), else the index of the branch below the root."""
    groups = np.full(len(model.links), -1, dtype=np.int32)
    labels = {}
    for i, link in enumerate(model.links):
        if i == 0:
            continue
        if rule is not None:
            label = rule(link.name)
        else:
            j = i
            while model.links[j].parent != 0:
                j = model.links[j].parent
            label = model.links[j].name
        if label is None:
            continue
        groups[i] = labels.setdefault(label, len(labels))
    return groups


# ----------------------------------------------------------------------------
# grasp analysis
# ----------------------------------------------------------------------------
def min_gap(solids, group_a, group_b, search=0.5):
    return min(solids[i].min_gap(solids[j], search) for i in group_a for j in group_b)


def penetrations(model, q, groups, allowed=()):
    """Tested pairs of links (see check.pair_is_tested) that overlap: [(volume, a, b)]."""
    solids = model.world_solids(q)
    boxes = [np.asarray(s.bounding_box()).reshape(2, 3) for s in solids]
    parents = [link.parent for link in model.links]
    out = []
    for i in range(len(solids)):
        for j in range(i + 1, len(solids)):
            if not geo.pair_is_tested(groups, parents, i, j):
                continue
            if tuple(sorted((model.links[i].name, model.links[j].name))) in allowed:
                continue
            if np.any(boxes[i][0] > boxes[j][1]) or np.any(boxes[j][0] > boxes[i][1]):
                continue
            volume = (solids[i] ^ solids[j]).volume()
            if volume > 1e-12:
                out.append((volume, model.links[i].name, model.links[j].name))
    return sorted(out, reverse=True)


def close_until_gap(model, q_open, q_full, group_a, group_b, groups, gap=CLOSED_GAP, allowed=()):
    """Largest u on the line q_open -> q_full with fingertip gap >= ``gap`` and no interpenetration."""

    def feasible(u):
        q = (1 - u) * q_open + u * q_full
        return min_gap(model.world_solids(q), group_a, group_b) >= gap and not penetrations(model, q, groups, allowed)

    samples = np.linspace(0.0, 1.0, 201)
    last = 0.0
    for u in samples:
        if not feasible(u):
            break
        last = u
    else:
        return 1.0
    lo, hi = last, min(last + samples[1], 1.0)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if feasible(mid) else (lo, mid)
    return lo


def contact_patch(model, q, group_a, group_b, band=2.5e-4, count=20000, seed=0):
    """Mean near-contact points of both fingertip groups and the mean direction a -> b."""
    import trimesh  # noqa: PLC0415

    solids = model.world_solids(q)
    rng = np.random.default_rng(seed)

    def surface(group):
        meshes = [trimesh.Trimesh(*solid_arrays(solids[i]), process=False) for i in group]
        area = np.array([m.area for m in meshes])
        pts = [m.sample(max(int(count * a / area.sum()), 50), seed=int(rng.integers(1 << 30))) for m, a in zip(meshes, area)]
        return np.concatenate(pts), [solid_arrays(solids[i]) for i in group]

    points_a, meshes_a = surface(group_a)
    points_b, meshes_b = surface(group_b)

    def nearest(points, meshes):
        best_p, best_d = None, None
        for vertices, faces in meshes:
            p, d = geo.closest_on_mesh(points, vertices, faces)
            if best_d is None:
                best_p, best_d = p, d
            else:
                take = d < best_d
                best_p[take], best_d[take] = p[take], d[take]
        return best_p, best_d

    near_b, dist_ab = nearest(points_a, meshes_b)
    near_a, dist_ba = nearest(points_b, meshes_a)
    gap = min(dist_ab.min(), dist_ba.min())
    sel_a, sel_b = dist_ab <= gap + band, dist_ba <= gap + band
    mids = np.concatenate([(points_a[sel_a] + near_b[sel_a]) / 2, (points_b[sel_b] + near_a[sel_b]) / 2])
    directions = np.concatenate([near_b[sel_a] - points_a[sel_a], points_b[sel_b] - near_a[sel_b]])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True) + 1e-12
    direction = directions.mean(0)
    return mids.mean(0), direction / np.linalg.norm(direction), gap


def snap_axis(vector, degrees=4.0):
    vector = vector / np.linalg.norm(vector)
    k = int(np.argmax(np.abs(vector)))
    if np.abs(vector[k]) >= np.cos(np.radians(degrees)):
        snapped = np.zeros(3)
        snapped[k] = np.sign(vector[k])
        return snapped
    return vector


def tool_frame(model, q_open, q_closed, group_a, group_b, snap=False, origin=None, approach_hint=None, cone_degrees=50.0):
    """Tool frame: origin at the pinch point (u = 1), x = closing direction (group a -> group b),
    z = approach direction: perpendicular to x and within ``cone_degrees`` of the direction from
    the centre of the root link to the pinch point (or of ``approach_hint``); inside that cone it
    is the direction along which the gripper passes the pinch point the least (u in [0, 1]).

    ``snap`` is for symmetric parallel grippers: axes within 4 degrees of a root axis and origin
    coordinates below 1 mm are snapped (removes sampling noise)."""
    point, x_axis, _ = contact_patch(model, q_closed, group_a, group_b)
    if snap:
        x_axis = snap_axis(x_axis)
        point = np.where(np.abs(point) < 1e-3, 0.0, point)
    if origin is not None:
        point = np.asarray(origin, dtype=float)
    clouds = []
    for u in np.linspace(0, 1, 5):
        solids = model.world_solids((1 - u) * q_open + u * q_closed)
        clouds.append(np.concatenate([solid_arrays(s)[0] for s in solids]))
    cloud = np.concatenate(clouds) - point
    # basis of the plane perpendicular to x
    helper = np.eye(3)[int(np.argmin(np.abs(x_axis)))]
    e1 = np.cross(x_axis, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(x_axis, e1)
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    candidates = np.cos(angles)[:, None] * e1 + np.sin(angles)[:, None] * e2
    protrusion = (cloud @ candidates.T).max(axis=0)
    if approach_hint is None:  # from the centre of the root link (palm or base) to the pinch point
        root_vertices = solid_arrays(model.links[0].solid)[0]
        approach_hint = point - (root_vertices.min(0) + root_vertices.max(0)) / 2
    hint = np.asarray(approach_hint, dtype=float)
    hint = hint - (hint @ x_axis) * x_axis
    protrusion = np.where(candidates @ (hint / np.linalg.norm(hint)) > np.cos(np.radians(cone_degrees)), protrusion, np.inf)
    z_axis = candidates[int(np.argmin(protrusion))]
    if snap:
        z_axis = snap_axis(z_axis)
        z_axis = z_axis - (z_axis @ x_axis) * x_axis
        z_axis /= np.linalg.norm(z_axis)
    y_axis = np.cross(z_axis, x_axis)
    tool = np.eye(4)
    tool[:3, 0], tool[:3, 1], tool[:3, 2], tool[:3, 3] = x_axis, y_axis, z_axis, point
    return tool, float((cloud @ z_axis).max())


# ----------------------------------------------------------------------------
# asset writer
# ----------------------------------------------------------------------------
def write_asset(model, *, q_open, q_closed, group_a, group_b, groups, tool, protrusion, meta, allowed=()):
    names = [link.name for link in model.links]
    vertices, faces, vertex_link = [], [], []
    offset = 0
    for i, link in enumerate(model.links):
        v, f = solid_arrays(link.solid)
        vertices.append(v)
        faces.append(f + offset)
        vertex_link.append(np.full(len(v), i))
        offset += len(v)
    for u in np.linspace(0, 1, 21):
        hits = penetrations(model, (1 - u) * q_open + u * q_closed, groups, allowed)
        if hits:
            raise AssertionError(f"{model.name}: interpenetration at u={u:.2f}: {hits[:3]}")
    width = max(len(group_a), len(group_b))
    pinch = -np.ones((2, width), dtype=np.int32)
    pinch[0, : len(group_a)], pinch[1, : len(group_b)] = group_a, group_b
    # the same geometry code as check.py measures pads and gaps on the final (float32) mesh
    asset = model.as_asset()
    asset.vertices = np.concatenate(vertices).astype(np.float32)
    asset.faces = np.concatenate(faces).astype(np.int32)
    asset.vertex_link = np.concatenate(vertex_link).astype(np.int32)
    asset.q_open, asset.q_closed, asset.tool, asset.pinch_links = np.asarray(q_open), np.asarray(q_closed), tool, pinch
    pads = geo.pad_centres(asset)
    regions = geo.tip_regions(asset)
    table = np.array(
        [
            [
                u,
                geo.fingertip_gap(asset, (1 - u) * q_open + u * q_closed, regions),
                min_gap(model.world_solids((1 - u) * q_open + u * q_closed), group_a, group_b),
            ]
            for u in np.linspace(0.0, 1.0, 41)
        ]
    )
    meta = dict(meta)
    meta.update(
        name=model.name,
        units="metres, radians",
        triangles=int(len(asset.faces)),
        links=len(names),
        source_links_merged_by_fixed_joints={link.name: link.merged for link in model.links if link.merged},
        simplification_notes=model.notes,
        triangles_before_simplification={link.name: int(link.tri_before) for link in model.links},
        allowed_overlap_pairs=[list(p) for p in allowed],
        closed_gap_target_m=CLOSED_GAP,
        tool_frame="origin = pinch point at u=1; x = closing direction (pinch group 0 -> group 1); z = approach direction",
        gap_table_columns=[
            "u",
            f"fingertip gap [m]: smallest distance between the two tip regions (within {geo.TIP_RADIUS * 1e3:.0f} mm of the pad centres)",
            "smallest distance between the two fingertip link groups [m]",
        ],
        pinch_group_0=[names[i] for i in group_a],
        pinch_group_1=[names[i] for i in group_b],
    )
    out = HERE / f"{model.name}.npz"
    np.savez_compressed(
        out,
        vertices=asset.vertices,
        faces=asset.faces,
        vertex_link=asset.vertex_link,
        link_names=np.array(names),
        joint_names=np.array([link.joint_name for link in model.links]),
        link_parent=np.array([link.parent for link in model.links], dtype=np.int32),
        joint_origin=np.stack([link.origin for link in model.links]).astype(np.float64),
        joint_type=np.array([link.jtype for link in model.links], dtype=np.int32),
        joint_axis=np.stack([link.axis for link in model.links]).astype(np.float64),
        joint_lower=np.array([link.lower for link in model.links], dtype=np.float64),
        joint_upper=np.array([link.upper for link in model.links], dtype=np.float64),
        q_open=np.asarray(q_open, dtype=np.float64),
        q_closed=np.asarray(q_closed, dtype=np.float64),
        tool=tool.astype(np.float64),
        opening_m=np.float64(table[0, 1]),
        closed_gap_m=np.float64(table[-1, 1]),
        pad_link=np.array([p[0] for p in pads], dtype=np.int32),
        pad_point=np.array([p[1] for p in pads], dtype=np.float64),
        link_finger=np.asarray(groups, dtype=np.int32),
        pinch_links=pinch,
        gap_table=table,
        tool_protrusion_m=np.float64(protrusion),
        ref_bounds_q0=np.stack([link.ref_bounds for link in model.links]).astype(np.float64),
        loop_links=np.array([[a, b] for a, _, b, _ in model.loops], dtype=np.int32).reshape(-1, 2),
        loop_points=np.array([[pa, pb] for _, pa, _, pb in model.loops], dtype=np.float64).reshape(-1, 2, 3),
        meta=np.array(json.dumps(meta)),
    )
    print(
        f"wrote {out.name}: {len(names)} links, {meta['triangles']} triangles, opening {table[0, 1] * 1e3:.1f} mm, "
        f"closed gap {table[-1, 1] * 1e3:.2f} mm (link distance {table[-1, 2] * 1e3:.2f} mm), protrusion {protrusion * 1e3:.1f} mm"
    )
    for note in model.notes:
        print("   note:", note)


def finish(model, *, q_open, q_full, pinch, meta, finger_rule=None, snap=False, origin=None, allowed=(), boost=(), approach_hint=None, simplify=True):
    """Common tail: simplify, find q_closed on the line q_open -> q_full, tool frame, write."""
    if simplify:
        simplify_model(model, boost=boost)
    groups = finger_groups(model, finger_rule)
    group_a = [model.index(n) for n in pinch[0]]
    group_b = [model.index(n) for n in pinch[1]]
    hits = penetrations(model, q_open, groups, allowed)
    if hits:
        raise AssertionError(f"{model.name}: interpenetration at the open pose: {hits[:4]}")
    u = close_until_gap(model, q_open, q_full, group_a, group_b, groups, allowed=allowed)
    q_closed = (1 - u) * q_open + u * q_full
    tool, protrusion = tool_frame(model, q_open, q_closed, group_a, group_b, snap=snap, origin=origin, approach_hint=approach_hint)
    meta = dict(meta, closing_fraction_of_full_motion=float(u))
    write_asset(model, q_open=q_open, q_closed=q_closed, group_a=group_a, group_b=group_b, groups=groups, tool=tool, protrusion=protrusion, meta=meta, allowed=allowed)
    return model


# ----------------------------------------------------------------------------
# pinch design for multi-finger hands
# ----------------------------------------------------------------------------
def _joint_index(model, name):
    for i, link in enumerate(model.links):
        if link.joint_name == name:
            return i
    return model.index(name)


def finger_pad(model, q, distal, flex_joints, q_curl, fraction=0.62):
    """Pad point and outward pad normal of a fingertip, in the frame of link ``distal``.

    The pad is on the side toward which the tip moves when the flexion joints curl
    (``q`` -> ``q_curl``), at ``fraction`` of the distal link length from its joint.
    """
    import trimesh  # noqa: PLC0415

    d = model.index(distal)
    transforms = model.fk(q)
    vertices, faces = solid_arrays(model.links[d].solid)
    samples = np.asarray(trimesh.Trimesh(vertices, faces, process=False).sample(8000, seed=1))
    axis = samples.mean(0)
    axis /= np.linalg.norm(axis)
    length = float((samples @ axis).max())
    tip = samples[int(np.argmax(samples @ axis))]
    step = np.array(q, dtype=float)
    for name in flex_joints:
        j = _joint_index(model, name)
        step[j] = q[j] + 0.05 * np.sign(q_curl[j] - q[j])
    step = model.q_from({}, base=step)
    moved = model.fk(step)
    world0 = transforms[d, :3, :3] @ tip + transforms[d, :3, 3]
    world1 = moved[d, :3, :3] @ tip + moved[d, :3, 3]
    flex = transforms[d, :3, :3].T @ (world1 - world0)
    flex -= (flex @ axis) * axis
    flex /= np.linalg.norm(flex)
    centre = fraction * length * axis
    rel = samples - centre
    along = rel @ flex
    lateral = np.linalg.norm(rel - along[:, None] * flex, axis=1)
    point = samples[int(np.argmax(along - 4.0 * lateral))]
    return point, flex


def design_hand_pinch(model, cfg, seed=0, starts=24):
    """Joint values of a thumb-finger pinch for a multi-finger hand.

    The thumb joints and the flexion joints of the opposing finger are optimised so that the
    thumb pad and the finger pad meet with opposed normals. The other fingers copy the
    flexion of the opposing finger. Returns (q_open, q_full); q_full has the pads in contact,
    so the final q_closed is found later on the line q_open -> q_full.
    """
    from scipy.optimize import minimize  # noqa: PLC0415

    fixed = cfg.get("fixed", {})
    q_base = model.q_from(fixed)
    thumb = [_joint_index(model, n) for n in cfg["thumb"]]
    finger = [_joint_index(model, n) for n in cfg["finger"]]
    followers = []  # pairs (follower joint, lead joint)
    for entry in cfg.get("followers", []):
        if isinstance(entry, dict):
            followers += [(_joint_index(model, a), _joint_index(model, b)) for a, b in entry.items()]
        else:
            followers += [(_joint_index(model, a), j) for a, j in zip(entry, finger, strict=True)]
    variables = thumb + finger
    lower = np.array([model.links[j].lower for j in variables])
    upper = np.array([model.links[j].upper for j in variables])
    for name, (lo, hi) in cfg.get("bounds", {}).items():
        k = variables.index(_joint_index(model, name))
        lower[k], upper[k] = max(lower[k], lo), min(upper[k], hi)

    def expand(x):
        q = q_base.copy()
        q[variables] = x
        for j_follow, j_lead in followers:
            q[j_follow] = np.clip(q[j_lead], model.links[j_follow].lower, model.links[j_follow].upper)
        return model.q_from({}, base=q)

    # open pose: fingers straight, thumb flexion joints open
    open_values = dict(cfg.get("finger_open", {}))
    q_ref = expand(np.clip(np.zeros(len(variables)), lower, upper))
    q_curl = expand(np.where(np.abs(upper) >= np.abs(lower), upper, lower))
    d_thumb, d_finger = model.index(cfg["thumb_distal"]), model.index(cfg["finger_distal"])
    pad_t, normal_t = finger_pad(model, q_ref, cfg["thumb_distal"], cfg["thumb_flex"], q_curl, cfg.get("pad_fraction", 0.62))
    pad_f, normal_f = finger_pad(model, q_ref, cfg["finger_distal"], cfg["finger"], q_curl, cfg.get("pad_fraction", 0.62))
    preferred = np.array([cfg.get("preferred", {}).get(model.links[j].joint_name, np.nan) for j in variables])
    default_pref = lower + 0.35 * (upper - lower)
    preferred = np.where(np.isnan(preferred), default_pref, preferred)
    weight_pref = cfg.get("weight_preferred", 0.02)

    def pads(x):
        transforms = model.fk(expand(x))
        pt = transforms[d_thumb, :3, :3] @ pad_t + transforms[d_thumb, :3, 3]
        pf = transforms[d_finger, :3, :3] @ pad_f + transforms[d_finger, :3, 3]
        nt = transforms[d_thumb, :3, :3] @ normal_t
        nf = transforms[d_finger, :3, :3] @ normal_f
        return pt, pf, nt, nf

    def energy(x):
        pt, pf, nt, nf = pads(x)
        return (
            np.sum((pt - pf) ** 2) / 1e-4
            + cfg.get("weight_normal", 0.6) * (1.0 + nt @ nf)
            + weight_pref * np.sum(((x - preferred) / (upper - lower)) ** 2)
        )

    rng = np.random.default_rng(seed)
    best = None
    for k in range(starts):
        x0 = preferred if k == 0 else rng.uniform(lower, upper)
        result = minimize(energy, x0, method="L-BFGS-B", bounds=list(zip(lower, upper)))
        if best is None or result.fun < best.fun:
            best = result
    pt, pf, nt, nf = pads(best.x)
    q_full = expand(best.x)
    x_open = best.x.copy()
    for k, j in enumerate(variables):
        name = model.links[j].joint_name
        if j in finger:
            x_open[k] = open_values.get(name, np.clip(0.0, lower[k], upper[k]))
        elif name in cfg.get("thumb_open", {}):
            x_open[k] = cfg["thumb_open"][name]
    q_open = expand(x_open)
    info = dict(
        pad_distance_at_target_mm=float(np.linalg.norm(pt - pf) * 1e3),
        pad_normal_dot_at_target=float(nt @ nf),
        energy=float(best.fun),
        solution={model.links[j].joint_name: float(v) for j, v in zip(variables, best.x)},
    )
    print(f"   pinch design {model.name}: {json.dumps(info)}")
    return q_open, q_full, info


# ----------------------------------------------------------------------------
# the grippers
# ----------------------------------------------------------------------------
def newton_meta(folder, urdf, license_name, extra):
    asset = newton_asset_path(folder)
    return dict(
        source=f"{NEWTON_ASSETS_URL}/tree/{NEWTON_ASSETS_REVISION}/{folder}",
        source_revision=NEWTON_ASSETS_REVISION,
        source_file=f"{folder}/{urdf}",
        source_file_sha256=sha256(asset / urdf),
        license=license_name,
        license_file=f"licenses/{extra.pop('license_dir')}/LICENSE",
        license_sha256=sha256(asset / "LICENSE"),
        **extra,
    )


def superdex_meta(relative, license_name, extra):
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=SUPERDEX_ROOT, capture_output=True, text=True, check=False).stdout.strip()
    bot = SUPERDEX_ROOT / relative
    return dict(
        source=f"{SUPERDEX_URL}/tree/{revision}/{Path(relative).parent.as_posix()}",
        source_revision=revision,
        source_file=relative,
        source_file_sha256=sha256(bot),
        license=license_name,
        license_file=f"licenses/{extra.pop('license_dir')}/LICENSE",
        **extra,
    )


def build_franka_hand():
    asset = newton_asset_path("franka_emika_panda")
    urdf = asset / "urdf/fr3_franka_hand.urdf"
    model = load_urdf("franka_hand", urdf, "fr3_hand", lambda f: asset / f.removeprefix("package://franka_emika_panda/"))
    collapse_fixed(model)  # also drops the frame-only link fr3_hand_tcp; it becomes ``tool``
    q_open = model.q_from({"fr3_finger_joint1": 0.04})
    q_full = model.q_from({"fr3_finger_joint1": 0.0})
    meta = newton_meta(
        "franka_emika_panda",
        "urdf/fr3_franka_hand.urdf",
        "Apache-2.0",
        dict(
            license_dir="franka_hand",
            description="Franka FR3 hand (detached hand subtree fr3_hand, fr3_leftfinger, fr3_rightfinger)",
            upstream="https://github.com/frankarobotics/franka_description at d9841cf",
            geometry="Palm: original collision mesh hand.stl, decimated. Fingers: boolean union of the four original collision boxes of each finger.",
            grasp="Both prismatic finger joints move together (URDF mimic). u=0: joint 0.04 m (80 mm nominal opening). u=1: 0.5 mm gap.",
            tool_note="Tool origin is the authored TCP fr3_hand_tcp = (0, 0, 0.1034) in fr3_hand.",
        ),
    )
    return finish(
        model, q_open=q_open, q_full=q_full, pinch=(["fr3_leftfinger"], ["fr3_rightfinger"]), meta=meta, snap=True, origin=(0.0, 0.0, 0.1034)
    )


def build_robotiq_2f85():
    relative = "assets/bots/grippers/2f_85/2f_85.superdex_bot"
    model = load_superdex("robotiq_2f85", SUPERDEX_ROOT / relative)
    collapse_fixed(model)
    # Closed loop (SuperDex "cycles"): inner knuckle and finger tip form a parallelogram four-bar with
    # the driven knuckle, so inner_knuckle = knuckle and finger_tip = -knuckle (all three axes are -y).
    for side in ("left", "right"):
        master = f"2f_85_{side}_knuckle_link"
        model.links[model.index(f"2f_85_{side}_inner_knuckle_link")].mimic = (master, 1.0, 0.0)
        model.links[model.index(f"2f_85_{side}_finger_tip_link")].mimic = (master, -1.0, 0.0)
        for link in ("inner_knuckle", "finger_tip"):
            passive = model.links[model.index(f"2f_85_{side}_{link}_link")]
            passive.lower, passive.upper = -0.8, 0.8
    q_open = model.q_from({})
    q_full = model.q_from({"2f_85_left_knuckle_joint": 0.8, "2f_85_right_knuckle_joint": -0.8})
    _check_2f85_loop(model, q_full)
    allowed = [
        tuple(sorted((f"2f_85_{side}_inner_knuckle_link", f"2f_85_{side}_{other}_link")))
        for side in ("left", "right")
        for other in ("knuckle", "finger_tip")
    ]
    meta = superdex_meta(
        relative,
        "BSD-2-Clause",
        dict(
            license_dir="robotiq_2f85",
            description="Robotiq 2F-85 adaptive gripper (SuperDex description, derived from ros-industrial/robotiq)",
            geometry="SuperDex collision meshes (.mochi.h5), decimated. 2f_85_world and 2f_85_base_link are one root link; each finger link is merged into its knuckle link (fixed joint).",
            grasp="One drive: knuckle joints 0 -> about 0.8 rad. The closed four-bar loop is replaced by its exact parallelogram solution: inner_knuckle = knuckle, finger_tip = -knuckle, so the pads stay parallel.",
        ),
    )
    return finish(
        model,
        q_open=q_open,
        q_full=q_full,
        pinch=(["2f_85_left_finger_tip_link"], ["2f_85_right_finger_tip_link"]),
        meta=meta,
        finger_rule=lambda n: "left" if "left" in n else "right",
        snap=True,
        allowed=allowed,
        boost=("2f_85_left_finger_tip_link", "2f_85_right_finger_tip_link"),
    )


def _check_2f85_loop(model, q_full):
    """Loop closures of the 2F-85 (SuperDex "cycles") as pairs of points that must coincide.

    The loop anchor on the finger tip must stay at one point of the inner knuckle for every
    joint value; this proves that the mimic relation solves the closed four-bar exactly.
    """
    cycles = model.meta.pop("superdex_cycles")
    names = json.loads((SUPERDEX_ROOT / "assets/bots/grippers/2f_85/2f_85.superdex_bot").read_text())["links"]
    loops = []
    for cycle in cycles:
        child = model.index(names[cycle["childLink"]]["name"])
        parent = model.index(names[cycle["parentLink"]]["name"])
        anchor_child = -np.asarray(cycle["jointFromChildLink"]["translation"])
        anchor_parent = None
        for u in np.linspace(0, 1, 9):
            transforms = model.fk(u * q_full)
            world = transforms[child, :3, :3] @ anchor_child + transforms[child, :3, 3]
            local = transforms[parent, :3, :3].T @ (world - transforms[parent, :3, 3])
            anchor_parent = local if anchor_parent is None else anchor_parent
            if np.linalg.norm(local - anchor_parent) > 1e-6:
                raise AssertionError("2F-85 loop closure violated by the mimic relation")
        loops.append((child, anchor_child, parent, anchor_parent))
    model.loops = loops


def build_openarm_gripper():
    relative = "assets/bots/grippers/openarm_v20/left/openarm_v20_left_gripper.superdex_bot"
    model = load_superdex("openarm_gripper", SUPERDEX_ROOT / relative)
    collapse_fixed(model)  # drops the frame-only link site_left_camera
    q_open = model.q_from({"openarm_left_finger_joint1": 0.7854, "openarm_left_finger_joint2": 0.7854})
    q_full = model.q_from({})
    meta = superdex_meta(
        relative,
        "Apache-2.0",
        dict(
            license_dir="openarm_gripper",
            description="OpenArm V2.0 gripper by Enactic, left side (SuperDex description)",
            geometry="SuperDex collision meshes (.mochi.h5), decimated. The frame-only link site_left_camera is dropped.",
            grasp="Two revolute fingers move together. u=0: both joints 0.7854 rad (upper limit, open). u=1: both joints 0 (closed).",
        ),
    )
    return finish(
        model,
        q_open=q_open,
        q_full=q_full,
        pinch=(["openarm_left_ee_link1"], ["openarm_left_ee_link2"]),
        meta=meta,
        snap=True,
        boost=("openarm_left_ee_link1", "openarm_left_ee_link2"),
    )


def build_allegro_hand():
    asset = newton_asset_path("wonik_allegro")
    urdf = asset / "urdf/allegro_hand_description_left.urdf"
    model = load_urdf("allegro_hand", urdf, "palm_link", lambda f: urdf.parent / f)
    collapse_fixed(model)
    joint = lambda k: f"joint_{k}.0"  # noqa: E731
    cfg = dict(
        thumb=[joint(12), joint(13), joint(14), joint(15)],
        thumb_flex=[joint(14), joint(15)],
        thumb_open={joint(14): 0.0, joint(15): 0.0},
        thumb_distal="link_15.0",
        finger=[joint(1), joint(2), joint(3)],
        finger_distal="link_3.0",
        followers=[[joint(5), joint(6), joint(7)], [joint(9), joint(10), joint(11)]],
        bounds={joint(1): (0.0, 1.2), joint(2): (0.0, 1.2), joint(3): (0.0, 1.0)},
        weight_normal=0.05,
        pad_fraction=0.8,
    )
    simplify_model(model)
    q_open, q_full, info = design_hand_pinch(model, cfg)
    meta = newton_meta(
        "wonik_allegro",
        "urdf/allegro_hand_description_left.urdf",
        "BSD-2-Clause",
        dict(
            license_dir="allegro_hand",
            description="Wonik Allegro Hand (left), original URDF collision boxes and fingertip spheres",
            geometry="Each link: boolean union of its original collision boxes. Each fingertip sphere (radius 12 mm, 24 segments) is merged into its distal link (fixed joint). No decimation needed.",
            grasp="Thumb-index pinch; the middle and ring fingers copy the index flexion. Joint values found by optimisation (pads meet with opposed normals), limits from the URDF.",
            pinch_design=info,
        ),
    )
    return finish(model, q_open=q_open, q_full=q_full, pinch=(["link_15.0"], ["link_3.0"]), meta=meta, simplify=False)


def build_h1_hand_left():
    asset = newton_asset_path("unitree_h1")
    urdf = asset / "urdf/h1_with_hand.urdf"
    model = load_urdf("h1_hand_left", urdf, "left_hand_link", lambda f: (urdf.parent / f).resolve())
    collapse_fixed(model)
    cfg = dict(
        thumb=["L_thumb_proximal_yaw_joint", "L_thumb_proximal_pitch_joint"],
        thumb_flex=["L_thumb_proximal_pitch_joint"],
        thumb_open={"L_thumb_proximal_pitch_joint": 0.0},
        thumb_distal="L_thumb_distal",
        finger=["L_index_proximal_joint"],
        finger_distal="L_index_intermediate",
        followers=[["L_middle_proximal_joint"], ["L_ring_proximal_joint"], ["L_pinky_proximal_joint"]],
        weight_normal=0.05,
        pad_fraction=0.8,
    )
    simplify_model(model, boost=("L_thumb_distal", "L_index_intermediate"))
    q_open, q_full, info = design_hand_pinch(model, cfg)
    meta = newton_meta(
        "unitree_h1",
        "urdf/h1_with_hand.urdf",
        "BSD-3-Clause",
        dict(
            license_dir="h1_hand_left",
            description="Unitree H1 left hand (subtree of left_hand_link in h1_with_hand.urdf; the arm is omitted)",
            upstream="https://github.com/unitreerobotics/unitree_ros/tree/a3b70ca/robots/h1_description",
            geometry="Original collision STL meshes, decimated. left_hand_link and L_hand_base_link are one root link (fixed joint).",
            grasp="Six coupled controls as in the URDF mimic joints (thumb intermediate = 1.6 x pitch, thumb distal = 2.4 x pitch, finger intermediate = proximal). Thumb-index pinch; middle, ring and pinky copy the index.",
            pinch_design=info,
        ),
    )
    return finish(model, q_open=q_open, q_full=q_full, pinch=(["L_thumb_distal"], ["L_index_intermediate"]), meta=meta, simplify=False)


def _build_superdex_hand(name, relative, cfg, pinch, meta_extra, license_name, boost=()):
    model = load_superdex(name, SUPERDEX_ROOT / relative)
    collapse_fixed(model)
    simplify_model(model, boost=boost)
    q_open, q_full, info = design_hand_pinch(model, cfg)
    meta = superdex_meta(relative, license_name, dict(meta_extra, pinch_design=info))
    return finish(model, q_open=q_open, q_full=q_full, pinch=pinch, meta=meta, simplify=False)


def build_wuji_hand():
    f = lambda finger, joint: f"l_{finger}_{joint}"  # noqa: E731
    cfg = dict(
        thumb=[f("thumb", "cmc_flex"), f("thumb", "cmc_abd"), f("thumb", "mcp"), f("thumb", "ip")],
        thumb_flex=[f("thumb", "mcp"), f("thumb", "ip")],
        thumb_open={f("thumb", "mcp"): 0.0, f("thumb", "ip"): 0.0},
        thumb_distal="l_thumb_distal",
        finger=[f("index_finger", "mcp_flex"), f("index_finger", "pip"), f("index_finger", "dip")],
        finger_distal="l_index_finger_distal",
        followers=[[f(n, "mcp_flex"), f(n, "pip"), f(n, "dip")] for n in ("middle_finger", "ring_finger", "pinky")],
        bounds={
            f("index_finger", "mcp_flex"): (0.0, 1.2),
            f("index_finger", "pip"): (0.0, 1.2),
            f("index_finger", "dip"): (0.0, 0.9),
            f("thumb", "mcp"): (0.0, 1.57),
            f("thumb", "ip"): (0.0, 1.57),
        },
        weight_normal=0.05,
        pad_fraction=0.8,
    )
    return _build_superdex_hand(
        "wuji_hand",
        "assets/bots/hands/wuji_hand2_beta1/left/wuji_hand2_beta1_left.superdex_bot",
        cfg,
        (["l_thumb_distal"], ["l_index_finger_distal"]),
        dict(
            license_dir="wuji_hand",
            description="Wuji Hand 2 (Beta 1), left (SuperDex description, from wuji-technology/wuji-description)",
            upstream="https://github.com/wuji-technology/wuji-description/tree/1407beed7f478f6ba472d1c42bbdee6f4eec8f7f/hand2/hand2_beta1",
            geometry="SuperDex collision meshes (.mochi.h5), decimated. Nail and pad links are merged into their distal links (fixed joints); frame-only tip links are dropped.",
            grasp="Thumb-index pinch; middle, ring and pinky copy the index flexion. Joint values found by optimisation, limits from the SuperDex file.",
        ),
        "MIT",
        boost=("l_thumb_distal", "l_index_finger_distal"),
    )


# ----------------------------------------------------------------------------
# procedural hands: original geometry made of boxes and capsules
# ----------------------------------------------------------------------------
# These hands have no source package. Every dimension and joint value below was chosen for this
# repository. This part of the script needs only numpy (no manifold3d, no trimesh).
#
# Palm frame (root link) of a procedural hand:
#   +z  from the wrist to the fingertips,
#   +y  out of the palm (the side toward which the fingers curl),
#   +x  toward the thumb side (left hand).
# Every finger link has its joint at the link origin and extends along its +z axis.
PROCEDURAL_CLEARANCE = 1.0e-3  # [m] smallest distance allowed between links that must not touch


def _outward(vertices, faces):
    """Flip the faces if the closed mesh has a negative volume."""
    vertices, faces = np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)
    return vertices, (faces if geo.signed_volume(vertices, faces) > 0 else faces[:, ::-1])


def prim_box(lo, hi):
    """Closed box between the corners ``lo`` and ``hi``: 8 vertices, 12 triangles."""
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=np.float64)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = [tri for a, b, c, d in quads for tri in ((a, b, c), (a, c, d))]
    return _outward(lo + corners * (hi - lo), faces)


def prim_capsule(radius, length, segments=12, rings=3, stacks=1):
    """Closed capsule about the z axis. The centres of its two half spheres are at z = 0 and z = ``length``.

    ``segments`` is the count around the axis, ``rings`` the count per half sphere and ``stacks``
    the count along the straight part.
    """
    polar = np.linspace(0.0, np.pi / 2, rings + 1)[1:]  # from the pole to the equator
    profile = [(radius * np.sin(a), -radius * np.cos(a)) for a in polar]
    profile += [(radius, length * k / stacks) for k in range(1, stacks + 1)]
    profile += [(radius * np.sin(a), length + radius * np.cos(a)) for a in polar[-2::-1]]
    angles = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    vertices = [[0.0, 0.0, -radius]]
    for r, z in profile:
        vertices += [[r * np.cos(a), r * np.sin(a), z] for a in angles]
    vertices.append([0.0, 0.0, length + radius])
    faces, last, top = [], len(vertices) - 1, 1 + (len(profile) - 1) * segments
    for k in range(segments):
        j = (k + 1) % segments
        faces.append([0, 1 + j, 1 + k])
        for ring in range(len(profile) - 1):
            a, b = 1 + ring * segments, 1 + (ring + 1) * segments
            faces += [[a + k, a + j, b + j], [a + k, b + j, b + k]]
        faces.append([last, top + k, top + j])
    return _outward(vertices, faces)


def _mesh_edges(faces):
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    return np.unique(edges, axis=0)


def _segment_distance(p1, q1, p2, q2):
    """Smallest distance between two sets of segments (all pairs): (distance, point on set 1, point on set 2)."""
    d1, d2 = q1 - p1, q2 - p2
    r = p1[:, None, :] - p2[None, :, :]
    a = np.einsum("ij,ij->i", d1, d1)[:, None]
    e = np.einsum("ij,ij->i", d2, d2)[None, :]
    b = d1 @ d2.T
    c = np.einsum("nj,nmj->nm", d1, r)
    f = np.einsum("mj,nmj->nm", d2, r)
    denom = a * e - b * b
    parallel = denom <= 1e-12 * a * e
    s = np.where(parallel, 0.0, np.clip((b * f - c * e) / np.where(parallel, 1.0, denom), 0.0, 1.0))
    t = (b * s + f) / e
    s = np.where(t < 0.0, np.clip(-c / a, 0.0, 1.0), np.where(t > 1.0, np.clip((b - c) / a, 0.0, 1.0), s))
    t = np.clip(t, 0.0, 1.0)
    distance = np.linalg.norm(r + s[..., None] * d1[:, None, :] - t[..., None] * d2[None, :, :], axis=2)
    n, m = np.unravel_index(int(np.argmin(distance)), distance.shape)
    return float(distance[n, m]), p1[n] + s[n, m] * d1[n], p2[m] + t[n, m] * d2[m]


def _edges_cross_faces(p, q, triangles):
    """Whether a segment p[i] -> q[i] passes through a triangle (``triangles`` [m, 3, 3])."""
    a, e1, e2 = triangles[:, 0], triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    normal = np.cross(e1, e2)
    side_p = np.einsum("nmj,mj->nm", p[:, None, :] - a[None], normal)
    side_q = np.einsum("nmj,mj->nm", q[:, None, :] - a[None], normal)
    n, m = np.nonzero(side_p * side_q < 0.0)
    if len(n) == 0:
        return False
    t = side_p[n, m] / (side_p[n, m] - side_q[n, m])
    w = p[n] + t[:, None] * (q[n] - p[n]) - a[m]
    scale = np.einsum("ij,ij->i", normal[m], normal[m])
    u = np.einsum("ij,ij->i", np.cross(w, e2[m]), normal[m]) / scale
    v = np.einsum("ij,ij->i", np.cross(e1[m], w), normal[m]) / scale
    return bool(np.any((u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)))


def _meeting(vertices, index, lo, hi):
    """Rows of ``index`` (edges or faces) whose bounding box meets the box between ``lo`` and ``hi``."""
    points = vertices[index]
    return index[np.all(points.min(axis=1) <= hi, axis=1) & np.all(points.max(axis=1) >= lo, axis=1)]


def mesh_distance(mesh_a, mesh_b):
    """Exact distance between two closed triangle meshes: (distance, point on a, point on b).

    The distance is 0 (and the points are None) if the meshes intersect or one holds the other.
    """
    (va, fa), (vb, fb) = mesh_a, mesh_b
    ea, eb = _mesh_edges(fa), _mesh_edges(fb)
    lo, hi = np.maximum(va.min(0), vb.min(0)), np.minimum(va.max(0), vb.max(0))
    if np.all(lo <= hi):  # the bounding boxes overlap: an intersection can only be inside the overlap
        ea_in, eb_in, fa_in, fb_in = _meeting(va, ea, lo, hi), _meeting(vb, eb, lo, hi), _meeting(va, fa, lo, hi), _meeting(vb, fb, lo, hi)
        if (
            (len(ea_in) and len(fb_in) and _edges_cross_faces(va[ea_in[:, 0]], va[ea_in[:, 1]], vb[fb_in]))
            or (len(eb_in) and len(fa_in) and _edges_cross_faces(vb[eb_in[:, 0]], vb[eb_in[:, 1]], va[fa_in]))
            or geo.points_inside(va[:1], vb, fb)[0]
            or geo.points_inside(vb[:1], va, fa)[0]
        ):
            return 0.0, None, None
    # Upper bound from the vertices. A part farther than the bound from the box of the other mesh is not needed.
    pairs = np.linalg.norm(va[:, None, :] - vb[None, :, :], axis=2)
    i, j = np.unravel_index(int(np.argmin(pairs)), pairs.shape)
    best = (float(pairs[i, j]), va[i], vb[j])
    margin = best[0] * (1.0 + 1e-9) + 1e-12
    ea, fa = _meeting(va, ea, vb.min(0) - margin, vb.max(0) + margin), _meeting(va, fa, vb.min(0) - margin, vb.max(0) + margin)
    eb, fb = _meeting(vb, eb, va.min(0) - margin, va.max(0) + margin), _meeting(vb, fb, va.min(0) - margin, va.max(0) + margin)
    points_a, points_b = va[np.unique(fa)], vb[np.unique(fb)]
    on_b, d_ab = geo.closest_on_mesh(points_a, vb, fb)
    on_a, d_ba = geo.closest_on_mesh(points_b, va, fa)
    i, j = int(np.argmin(d_ab)), int(np.argmin(d_ba))
    candidates = [best, (float(d_ab[i]), points_a[i], on_b[i]), (float(d_ba[j]), on_a[j], points_b[j])]
    if len(ea) and len(eb):
        candidates.append(_segment_distance(va[ea[:, 0]], va[ea[:, 1]], vb[eb[:, 0]], vb[eb[:, 1]]))
    return min(candidates, key=lambda row: row[0])


def _capsule_link(name, parent, origin, joint, axis, limits, radius, length, fine=False):
    """Link whose shape is one capsule from its joint (link origin) along +z."""
    link = Link(name, parent, np.asarray(origin, dtype=np.float64), joint_name=joint)
    if joint:
        link.jtype, link.axis, (link.lower, link.upper) = REVOLUTE, np.asarray(axis, dtype=np.float64), limits
    link.mesh = prim_capsule(radius, length, segments=20, rings=5, stacks=6) if fine else prim_capsule(radius, length)
    link.shape = f"capsule, radius {radius * 1e3:.1f} mm, between z = 0 and z = {length * 1e3:.1f} mm"
    return link


def _box_link(name, parent, origin, joint, axis, limits, lo, hi):
    """Link whose shape is one box between the corners ``lo`` and ``hi`` (link frame)."""
    link = Link(name, parent, np.asarray(origin, dtype=np.float64), joint_name=joint)
    if joint:
        link.jtype, link.axis, (link.lower, link.upper) = REVOLUTE, np.asarray(axis, dtype=np.float64), limits
    link.mesh = prim_box(lo, hi)
    size = (np.asarray(hi) - np.asarray(lo)) * 1e3
    link.shape = f"box, {size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} mm"
    return link


def generic_hand(name, spec):
    """Kinematic model of a procedural hand: a palm box, a thumb with four joints, fingers with three joints.

    ``spec`` keys:
      palm      half extents of the palm box [m]; its centre is the origin of the palm frame.
      thumb     ``base`` (position of the first thumb joint in the palm frame), ``splay`` (angle [rad]
                between the thumb and +z at joint value 0), ``lengths`` (base, metacarpal, proximal,
                distal; the distal length ends at the tip), ``radii`` and ``limits`` (four joint ranges).
      fingers   list of (name, position of the first joint, three lengths, three radii).
      finger_limits  three joint ranges [rad].
      fine      names of the links that get a fine mesh (the two fingertips of the pinch).
      box       optional (width, thickness) [m]: the metacarpal and proximal links of the thumb and the
                proximal and middle links of the fingers are boxes of this cross-section, not capsules.

    Thumb: the base link is a short post along +z. ``thumb_rotation`` turns it about +z: at 0 the thumb
    lies beside the palm in the x-z plane, at 90 degrees it stands in front of the palm in a y-z plane.
    ``thumb_cmc``, ``thumb_mcp`` and ``thumb_ip`` have parallel axes and curl the thumb toward the
    fingers. Fingers: ``<finger>_mcp``, ``<finger>_pip`` and ``<finger>_dip`` curl the finger toward +y.
    """
    palm = np.asarray(spec["palm"], dtype=np.float64)
    box = spec.get("box")
    links = [_box_link("palm", -1, np.eye(4), "", None, None, -palm, palm)]

    def chain(names, joints, origins, axes, limits, lengths, radii, width_axis, boxed):
        parent = 0
        for k, link_name in enumerate(names):
            last = k == len(names) - 1
            if box is not None and boxed[k]:  # the box passes each of its two joints by half its thickness
                half = np.full(3, box[1] / 2)
                half[width_axis] = box[0] / 2
                link = _box_link(link_name, parent, origins[k], joints[k], axes[k], limits[k], -half, [half[0], half[1], lengths[k] + half[2]])
            else:
                length = lengths[k] - radii[k] if last else lengths[k]
                link = _capsule_link(link_name, parent, origins[k], joints[k], axes[k], limits[k], radii[k], length, fine=link_name in spec["fine"])
            parent = len(links)
            links.append(link)

    along = lambda length: transform(None, (0.0, 0.0, length))  # noqa: E731
    thumb = spec["thumb"]
    lengths = thumb["lengths"]
    chain(
        [f"thumb_{part}" for part in ("base", "metacarpal", "proximal", "distal")],
        ["thumb_rotation", "thumb_cmc", "thumb_mcp", "thumb_ip"],
        [transform(None, thumb["base"]), transform(rpy_matrix((0.0, thumb["splay"], 0.0)), (0.0, 0.0, lengths[0])), along(lengths[1]), along(lengths[2])],
        [(0.0, 0.0, 1.0), (0.0, -1.0, 0.0), (0.0, -1.0, 0.0), (0.0, -1.0, 0.0)],
        thumb["limits"],
        lengths,
        thumb["radii"],
        1,
        (False, True, True, False),
    )
    for finger, base, lengths, radii in spec["fingers"]:
        chain(
            [f"{finger}_{part}" for part in ("proximal", "middle", "distal")],
            [f"{finger}_{part}" for part in ("mcp", "pip", "dip")],
            [transform(None, base), along(lengths[0]), along(lengths[1])],
            [(-1.0, 0.0, 0.0)] * 3,
            spec["finger_limits"],
            lengths,
            radii,
            0,
            (True, True, False),
        )
    model = Model(name, links)
    world = model.fk(np.zeros(len(links)))
    for i, link in enumerate(model.links):  # layout at joint value 0, from the primitive itself
        points = link.mesh[0] @ world[i, :3, :3].T + world[i, :3, 3]
        link.ref_bounds = np.stack([points.min(0), points.max(0)])
        link.tri_before = len(link.mesh[1])
    return model


def hand_pose(model, thumb, index, follow):
    """Joint vector [rad] from angles in degrees: four thumb joints, three index joints.

    Every other finger takes the index angles times its factor in ``follow``.
    """
    values = dict(zip(("thumb_rotation", "thumb_cmc", "thumb_mcp", "thumb_ip"), np.radians(thumb), strict=True))
    for finger, factor in {"index": 1.0, **follow}.items():
        values.update({f"{finger}_{joint}": factor * np.radians(angle) for joint, angle in zip(("mcp", "pip", "dip"), index, strict=True)})
    return model.q_from(values)


def planar_pinch(model, spec, index, contact):
    """Thumb angles [deg] (rotation, cmc, mcp, ip) of a tip pinch with the index finger, in closed form.

    The thumb stands in the plane of the index finger (``thumb_rotation`` = 90 degrees). ``index`` holds
    the three index angles [deg] of the pinch. The two tip spheres touch. On each fingertip the contact
    point is ``contact`` degrees away from the tip axis, on the pad side. The last thumb link follows
    from this; the two links before it are a planar two-link arm.
    """
    finger, thumb = spec["fingers"][0], spec["thumb"]
    if finger[0] != "index" or abs(finger[1][0] - thumb["base"][0]) > 1e-9:
        raise ValueError("the thumb base must have the x coordinate of the index finger")
    radius_i, radius_t = finger[3][2], thumb["radii"][3]
    world = model.fk(hand_pose(model, (90.0, 0.0, 0.0, 0.0), index, {}))[model.index("index_distal")]
    centre_i = world[:3, :3] @ [0.0, 0.0, finger[2][2] - radius_i] + world[:3, 3]  # centre of the index tip sphere
    gamma = np.radians(contact)
    normal = -(np.cos(gamma) * world[:3, 2] + np.sin(gamma) * world[:3, 1])  # from the thumb tip to the index tip
    centre_t = centre_i - (radius_i + radius_t) * normal
    # From here on: 2D in the thumb plane, (y, z) of the palm frame; angles are measured from +z toward +y.
    psi = np.arctan2(normal[1], normal[2]) + gamma  # direction of the last thumb link
    ip = centre_t[1:] - (thumb["lengths"][3] - radius_t) * np.array([np.sin(psi), np.cos(psi)])
    reach = ip - (np.asarray(thumb["base"])[1:] + [0.0, thumb["lengths"][0]])
    a, b = thumb["lengths"][1], thumb["lengths"][2]
    cosine = (reach @ reach - a * a - b * b) / (2 * a * b)
    if abs(cosine) > 1.0:
        raise ValueError("the thumb cannot reach the index fingertip")
    mcp = np.arccos(cosine)
    psi_1 = np.arctan2(reach[0], reach[1]) + np.arctan2(b * np.sin(mcp), a + b * np.cos(mcp))  # direction of the metacarpal
    return 90.0, float(np.degrees(thumb["splay"] - psi_1)), float(np.degrees(mcp)), float(np.degrees(psi_1 - mcp - psi))


def _procedural_view(model, groups, pinch):
    """GripperAsset with the meshes of a procedural model (float32, as stored in the file)."""
    asset = model.as_asset()
    asset.vertices = np.concatenate([link.mesh[0] for link in model.links]).astype(np.float32)
    offsets = np.cumsum([0] + [len(link.mesh[0]) for link in model.links])
    asset.faces = np.concatenate([link.mesh[1] + offsets[i] for i, link in enumerate(model.links)]).astype(np.int32)
    asset.vertex_link = np.concatenate([np.full(len(link.mesh[0]), i) for i, link in enumerate(model.links)]).astype(np.int32)
    asset.link_finger, asset.pinch_links = groups, pinch
    return asset


def procedural_clearance(asset, q, skip=()):
    """Smallest exact distance between two links that must not touch: (distance, name a, name b).

    The pairs are those of ``check.pair_is_tested``; the pairs in ``skip`` (the fingertips) are left out.
    """
    meshes = geo.world_link_meshes(asset, q)
    worst = (np.inf, "", "")
    for i in range(asset.num_links):
        for j in range(i + 1, asset.num_links):
            if (i, j) in skip or not geo.pair_is_tested(asset.link_finger, asset.link_parent, i, j):
                continue
            (va, _), (vb, _) = meshes[i], meshes[j]
            apart = np.maximum(np.maximum(va.min(0) - vb.max(0), vb.min(0) - va.max(0)), 0.0)
            if np.linalg.norm(apart) >= min(worst[0], 5.0 * PROCEDURAL_CLEARANCE):
                continue
            worst = min(worst, (mesh_distance(meshes[i], meshes[j])[0], asset.link_names[i], asset.link_names[j]))
    return worst


def procedural_tool_frame(asset, group_a, group_b, approach):
    """Tool frame of a procedural hand, on the stored meshes.

    Origin: middle of the two closest fingertip points at u = 1. x: from fingertip group a to group b.
    z: the direction ``approach`` (root frame), made perpendicular to x. Also returns the most that the
    hand passes the origin along z (u in [0, 1]).
    """
    meshes = geo.world_link_meshes(asset, asset.q_closed)
    _, on_a, on_b = min((mesh_distance(meshes[i], meshes[j]) for i in group_a for j in group_b), key=lambda row: row[0])
    point, x_axis = (on_a + on_b) / 2, (on_b - on_a) / np.linalg.norm(on_b - on_a)
    z_axis = np.asarray(approach, dtype=np.float64) - (np.asarray(approach, dtype=np.float64) @ x_axis) * x_axis
    z_axis /= np.linalg.norm(z_axis)
    cloud = np.concatenate([grippers.vertices(asset, u).astype(np.float64) for u in np.linspace(0.0, 1.0, 5)]) - point
    tool = np.eye(4)
    tool[:3, 0], tool[:3, 1], tool[:3, 2], tool[:3, 3] = x_axis, np.cross(z_axis, x_axis), z_axis, point
    return tool, float((cloud @ z_axis).max())


def pinch_side_margin(asset, u, depth=0.03):
    """How well the plane between the two pad centres separates the thumb from the rest of the hand [m].

    Only the part of the hand less than ``depth`` behind the pad centres (along the approach direction)
    counts: this is where a clamped sheet is. Positive: every vertex of the thumb group is on the thumb
    side of the plane and every other vertex is on the other side, by at least this distance.
    """
    world = grippers.link_transforms(asset, grippers.joint_values(asset, np.float64(u)))
    pads = [world[asset.pad_link[k], :3, :3] @ asset.pad_point[k] + world[asset.pad_link[k], :3, 3] for k in (0, 1)]
    across = (pads[1] - pads[0]) / np.linalg.norm(pads[1] - pads[0])
    approach = asset.tool[:3, 2] - across * (asset.tool[:3, 2] @ across)
    approach /= np.linalg.norm(approach)
    points = grippers.vertices(asset, u).astype(np.float64) - (pads[0] + pads[1]) / 2
    side = np.where(asset.link_finger[asset.vertex_link] == asset.link_finger[asset.pad_link[0]], -1.0, 1.0) * (points @ across)
    return float(side[points @ approach > -depth].min())


def finish_procedural(model, *, q_open, q_full, pinch, approach, meta):
    """Tail for a procedural hand: find q_closed on the line q_open -> q_full, tool frame, checks, write."""
    names = [link.name for link in model.links]
    groups = finger_groups(model)
    group_a, group_b = ([model.index(n) for n in side] for side in pinch)
    pinch_links = np.array([group_a, group_b], dtype=np.int32)
    asset = _procedural_view(model, groups, pinch_links)
    tips = {(min(i, j), max(i, j)) for i in group_a for j in group_b}

    def tip_distance(q):
        meshes = geo.world_link_meshes(asset, q)
        return min(mesh_distance(meshes[i], meshes[j])[0] for i in group_a for j in group_b)

    # largest u on the line q_open -> q_full with a fingertip distance of at least CLOSED_GAP
    samples = np.linspace(0.0, 1.0, 51)
    last = 0.0
    for u in samples:
        if tip_distance((1 - u) * q_open + u * q_full) < CLOSED_GAP:
            break
        last = u
    else:
        raise AssertionError(f"{model.name}: the fingertips do not meet on the way to q_full")
    lo, hi = last, min(last + samples[1], 1.0)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if tip_distance((1 - mid) * q_open + mid * q_full) >= CLOSED_GAP else (lo, mid)
    q_closed = (1 - lo) * q_open + lo * q_full
    asset.q_open, asset.q_closed = q_open, q_closed
    for u in np.linspace(0.0, 1.0, 41):  # no other pair of links comes close for any u
        distance, a, b = procedural_clearance(asset, (1 - u) * q_open + u * q_closed, skip=tips)
        if distance < PROCEDURAL_CLEARANCE:
            raise AssertionError(f"{model.name}: {a} and {b} are {distance * 1e3:.2f} mm apart at u={u:.3f}")
    asset.tool, protrusion = procedural_tool_frame(asset, group_a, group_b, approach)
    pads = geo.pad_centres(asset)
    asset.pad_link, asset.pad_point = np.array([p[0] for p in pads], dtype=np.int32), np.array([p[1] for p in pads])
    side_margin = min(pinch_side_margin(asset, u) for u in np.linspace(0.0, 1.0, 41))
    if side_margin <= 0.0:  # a clamped sheet must meet only the two fingertips
        raise AssertionError(f"{model.name}: the plane between the pads does not separate the thumb from the fingers ({side_margin * 1e3:.2f} mm)")
    regions = geo.tip_regions(asset)
    table = np.array(
        [
            [u, geo.fingertip_gap(asset, (1 - u) * q_open + u * q_closed, regions), tip_distance((1 - u) * q_open + u * q_closed)]
            for u in np.linspace(0.0, 1.0, 41)
        ]
    )
    meta = dict(meta)
    meta.update(
        name=model.name,
        units="metres, radians",
        triangles=int(len(asset.faces)),
        links=len(names),
        source="Original procedural geometry made for this repository by build_assets.py. No source package.",
        license="Same license as this repository",
        license_file=f"licenses/{model.name}/NOTICE",
        primitives={link.name: link.shape for link in model.links},
        closing_fraction_of_full_motion=float(lo),
        source_links_merged_by_fixed_joints={},
        simplification_notes=[],
        triangles_before_simplification={link.name: int(link.tri_before) for link in model.links},
        allowed_overlap_pairs=[],
        closed_gap_target_m=CLOSED_GAP,
        tool_frame="origin = pinch point at u=1; x = closing direction (pinch group 0 -> group 1); z = approach direction",
        gap_table_columns=[
            "u",
            f"fingertip gap [m]: smallest distance between the two tip regions (within {geo.TIP_RADIUS * 1e3:.0f} mm of the pad centres)",
            "smallest distance between the two fingertip link groups [m]",
        ],
        pinch_group_0=[names[i] for i in group_a],
        pinch_group_1=[names[i] for i in group_b],
    )
    out = HERE / f"{model.name}.npz"
    np.savez_compressed(
        out,
        vertices=asset.vertices,
        faces=asset.faces,
        vertex_link=asset.vertex_link,
        link_names=np.array(names),
        joint_names=np.array([link.joint_name for link in model.links]),
        link_parent=np.array([link.parent for link in model.links], dtype=np.int32),
        joint_origin=np.stack([link.origin for link in model.links]).astype(np.float64),
        joint_type=np.array([link.jtype for link in model.links], dtype=np.int32),
        joint_axis=np.stack([link.axis for link in model.links]).astype(np.float64),
        joint_lower=np.array([link.lower for link in model.links], dtype=np.float64),
        joint_upper=np.array([link.upper for link in model.links], dtype=np.float64),
        q_open=np.asarray(q_open, dtype=np.float64),
        q_closed=np.asarray(q_closed, dtype=np.float64),
        tool=asset.tool.astype(np.float64),
        opening_m=np.float64(table[0, 1]),
        closed_gap_m=np.float64(table[-1, 1]),
        pad_link=asset.pad_link,
        pad_point=asset.pad_point.astype(np.float64),
        link_finger=np.asarray(groups, dtype=np.int32),
        pinch_links=pinch_links,
        gap_table=table,
        tool_protrusion_m=np.float64(protrusion),
        ref_bounds_q0=np.stack([link.ref_bounds for link in model.links]).astype(np.float64),
        loop_links=np.zeros((0, 2), dtype=np.int32),
        loop_points=np.zeros((0, 2, 3), dtype=np.float64),
        meta=np.array(json.dumps(meta)),
    )
    print(
        f"wrote {out.name}: {len(names)} links, {meta['triangles']} triangles, opening {table[0, 1] * 1e3:.1f} mm, "
        f"closed gap {table[-1, 1] * 1e3:.2f} mm (link distance {table[-1, 2] * 1e3:.2f} mm), protrusion {protrusion * 1e3:.1f} mm"
    )
    return model


HAND5_GENERIC = dict(  # five fingers, capsules only; about the size of a large human hand
    palm=(0.044, 0.013, 0.048),  # 88 mm wide, 26 mm thick, 96 mm long
    thumb=dict(
        base=(0.033, 0.006, -0.034),
        splay=np.radians(60.0),
        lengths=(0.010, 0.050, 0.040, 0.030),
        radii=(0.012, 0.0105, 0.010, 0.0095),
        limits=[(0.0, 1.75), (-0.35, 1.0), (0.0, 1.4), (0.0, 1.4)],
    ),
    fingers=[
        ("index", (0.033, 0.0, 0.048), (0.046, 0.027, 0.024), (0.0092, 0.0088, 0.0084)),
        ("middle", (0.011, 0.0, 0.050), (0.050, 0.030, 0.025), (0.0092, 0.0088, 0.0084)),
        ("ring", (-0.011, 0.0, 0.047), (0.047, 0.028, 0.024), (0.0092, 0.0088, 0.0084)),
        ("pinky", (-0.033, 0.0, 0.042), (0.037, 0.022, 0.022), (0.0082, 0.0078, 0.0075)),
    ],
    finger_limits=[(0.0, 1.6), (0.0, 1.8), (0.0, 1.4)],
    fine=("thumb_distal", "index_distal"),
)
HAND4_GENERIC = dict(  # four fingers, box links with capsule fingertips; a large robot hand
    palm=(0.050, 0.016, 0.050),  # 100 mm wide, 32 mm thick, 100 mm long
    box=(0.022, 0.020),
    thumb=dict(
        base=(0.032, 0.008, -0.030),
        splay=np.radians(62.0),
        lengths=(0.012, 0.062, 0.048, 0.038),
        radii=(0.014, 0.011, 0.011, 0.012),
        limits=[(0.0, 1.75), (-0.35, 1.0), (0.0, 1.4), (0.0, 1.4)],
    ),
    fingers=[
        ("index", (0.032, 0.0, 0.050), (0.055, 0.040, 0.036), (0.011, 0.011, 0.011)),
        ("middle", (0.0, 0.0, 0.050), (0.055, 0.040, 0.036), (0.011, 0.011, 0.011)),
        ("ring", (-0.032, 0.0, 0.050), (0.055, 0.040, 0.036), (0.011, 0.011, 0.011)),
    ],
    finger_limits=[(0.0, 1.6), (0.0, 1.8), (0.0, 1.4)],
    fine=("thumb_distal", "index_distal"),
)


def _build_generic_hand(name, spec, index, description, geometry, follow=0.8, contact=50.0, thumb_open=-15.0):
    """Procedural hand with a thumb-index tip pinch.

    u = 1: the index finger has the angles ``index`` [deg] and the thumb meets it (``planar_pinch``).
    u = 0: the fingers are straight and the first flexion joint of the thumb is at ``thumb_open`` [deg].
    The other fingers take the index angles times ``follow``. The thumb stays in front of the palm,
    in the plane of the index finger, for every u.
    """
    model = generic_hand(name, spec)
    others = {finger[0]: follow for finger in spec["fingers"][1:]}
    thumb = planar_pinch(model, spec, index, contact)
    meta = dict(
        description=description,
        geometry=geometry,
        grasp=(
            "Thumb-index tip pinch in the plane of the index finger. u=0: fingers straight, thumb stretched out in front of the palm. "
            f"u=1: index at {index} degrees (mcp, pip, dip), thumb at {tuple(round(v, 2) for v in thumb)} degrees "
            f"(rotation, cmc, mcp, ip). The other fingers take the index angles times {follow}."
        ),
        tool_note="Tool z is the palm normal (+y of the palm frame), made perpendicular to tool x.",
    )
    return finish_procedural(
        model,
        q_open=hand_pose(model, (90.0, thumb_open, 0.0, 0.0), (0.0, 0.0, 0.0), others),
        q_full=hand_pose(model, thumb, index, others),
        pinch=(["thumb_distal"], ["index_distal"]),
        approach=(0.0, 1.0, 0.0),
        meta=meta,
    )


def build_hand5_generic():
    return _build_generic_hand(
        "hand5_generic",
        HAND5_GENERIC,
        (50.0, 45.0, 15.0),
        "Generic five-finger hand (left): palm, thumb and four fingers. Original geometry, not a model of a product.",
        "The palm is one box. Every other link is one capsule. All dimensions are in HAND5_GENERIC in build_assets.py.",
    )


def build_hand4_generic():
    return _build_generic_hand(
        "hand4_generic",
        HAND4_GENERIC,
        (35.0, 50.0, 20.0),
        "Generic four-finger robot hand (left): palm, thumb and three fingers. Original geometry, not a model of a product.",
        "The palm and the first two links of each finger are boxes (thumb: metacarpal and proximal link). The thumb base and the "
        "fingertip links are capsules. All dimensions are in HAND4_GENERIC in build_assets.py.",
    )


BUILDERS = {
    "franka_hand": build_franka_hand,
    "robotiq_2f85": build_robotiq_2f85,
    "openarm_gripper": build_openarm_gripper,
    "allegro_hand": build_allegro_hand,
    "h1_hand_left": build_h1_hand_left,
    "wuji_hand": build_wuji_hand,
    "hand5_generic": build_hand5_generic,
    "hand4_generic": build_hand4_generic,
}


def main(argv):
    selected = argv[1:] or list(BUILDERS)
    for name in selected:
        BUILDERS[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
