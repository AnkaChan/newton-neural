"""Deformable unit tests: random scenes of cloth pieces, tetrahedral solids, kinematic colliders and grippers.

Every sample is a new scene. Nothing is held by pins: an object moves a deformable only through
contact and friction. Colliders, clamps, pushers and grippers are closed components of the animated
"body" mesh, so the solver needs no change. Cloth and solids share one vertex array and collide with
each other.

Scene families
    drop    cloth pieces fall, lie or slide on a support (ground, table, ramp, sphere, capsule), alone or stacked
    clamp   one to four holders squeeze a cloth piece or the ends of a solid bar and stretch, compress, twist,
            shear or shake it; a holder is a pair of plates, a pair of rods, or a gripper or hand asset
    push    kinematic pushers wipe, poke and twist cloth pieces that lie on a support
    solid   solids fall, stack and get pushed or squeezed; a cloth piece may lie under them or fall over them

Lengths are metres, times seconds. Scenes are built with y up and then turned to the gravity axis.
"""

import importlib.util
from itertools import pairwise
import math
from pathlib import Path
import sys

import numpy as np
import torch

from . import primitives as P
from . import solids as T
from .meshing import random_piece
from .sequence import Sequence

FAMILIES = (("drop", 0.3), ("clamp", 0.3), ("push", 0.2), ("solid", 0.2))
FAR = -20.0                                   # ground height of a scene without ground


class _Scene:
    def __init__(self, rng, steps, dt, radius, gravity):
        self.rng, self.steps, self.dt, self.radius, self.gravity = rng, steps, dt, radius, gravity
        self.times = np.arange(steps + 1) * dt
        self.duration = max(steps * dt, dt)
        self.rest, self.faces, self.positions, self.velocity, self.parts, self.solids = [], [], [], [], [], []
        self.info = {"pieces": [], "solids": [], "colliders": [], "clamps": 0, "pushers": 0, "grippers": []}
        self._cursor = 0.0

    def cloth(self, piece, positions, velocity):
        flat = piece.vertices
        rest = np.stack((flat[:, 0] - flat[:, 0].min() + self._cursor, np.zeros(len(flat)), flat[:, 1]), -1)
        self._cursor = rest[:, 0].max() + 0.05          # rest shapes lie side by side
        self.rest.append(rest)
        self.faces.append(piece.faces)
        self.positions.append(positions)
        self.velocity.append(np.broadcast_to(velocity, positions.shape).copy())
        self.info["pieces"].append({"outline": piece.outline, "vertices": len(flat), "mean_edge": piece.mean_edge})

    def solid(self, name, vertices, tets, positions, velocity, material, number):
        """A tetrahedral solid: rest ``vertices``, start ``positions``, the fields of its TetMaterial."""
        rest = vertices - vertices.min(0) + np.array([self._cursor, 0, 0])
        self._cursor = rest[:, 0].max() + 0.05
        self.solids.append({"rest": rest, "tets": tets, "positions": positions,
                            "velocity": np.broadcast_to(velocity, positions.shape).copy(), "material": material})
        self.info["solids"].append({"name": name, "vertices": len(vertices), "tets": len(tets), "S": number,
                                    "mean_edge": T.mean_edge(vertices, tets), **material})

    def frames(self, kind, frames, faces):
        """A kinematic component given by its vertex positions [T, B, 3]."""
        self.parts.append([frames, faces])
        self.info["colliders"].append(kind)

    def part(self, kind, vertices, faces, *, rotation=None, pivot=None, shift=None):
        """A kinematic component. ``vertices`` [B, 3] at time 0; then x(t) = R(t) (x - pivot) + pivot + shift(t)."""
        frames = np.broadcast_to(vertices, (len(self.times), *vertices.shape))
        if rotation is not None:
            frames = np.einsum("tij,bj->tbi", rotation, vertices - pivot) + pivot
        if shift is not None:
            frames = frames + shift[:, None]
        self.parts.append([frames, faces])
        self.info["colliders"].append(kind)
        return len(self.parts) - 1

    def ground(self, height):
        vertices, faces = P.box((3.0, 0.05, 3.0))
        self.part("ground" if height > FAR else "none", vertices + np.array([0, height - 0.05, 0]), faces)

    def starts_inside(self, depth):
        """True if a cloth or solid vertex starts more than ``depth`` [m] inside a kinematic part.

        Jaws press up to one contact radius into what they hold; that is intended. Deeper means a part
        (a palm, another finger) cuts through the object.
        """
        points = np.concatenate(self.positions + [s["positions"] for s in self.solids])
        for frames, faces in ((p[0], p[1]) for p in self.parts):
            mesh = frames[0]
            near = points[((points > mesh.min(0) + depth) & (points < mesh.max(0) - depth)).all(1)]
            for block in np.array_split(near, max(len(near) * len(faces) // 2_000_000, 1)):
                if not len(block):
                    continue
                a, b, c = (mesh[faces[:, k]][None] - block[:, None] for k in range(3))
                la, lb, lc = (np.linalg.norm(v, axis=-1) for v in (a, b, c))
                solid_angle = 2 * np.arctan2(
                    np.einsum("pfi,pfi->pf", a, np.cross(b, c)),
                    la * lb * lc + np.einsum("pfi,pfi->pf", a, b) * lc + np.einsum("pfi,pfi->pf", b, c) * la
                    + np.einsum("pfi,pfi->pf", c, a) * lb)
                inside = block[np.abs(solid_angle.sum(1)) > 2 * math.pi]  # winding number above one half
                if len(inside) and (_surface_distance(inside, mesh, faces) > depth).any():
                    return True
        return False

    def sequence(self, name, axis, metadata):
        cloth = int(sum(len(r) for r in self.rest))
        offsets = np.cumsum([0] + [len(r) for r in self.rest])
        faces = (np.concatenate([f + o for f, o in zip(self.faces, offsets)]) if self.faces
                 else np.empty((0, 3), np.int64))
        body_offsets = np.cumsum([0] + [p[0].shape[1] for p in self.parts])
        body_faces = np.concatenate([p[1] + o for p, o in zip(self.parts, body_offsets)]).astype(np.int64)
        body = np.concatenate([p[0] for p in self.parts], 1)

        def tensor(array):                    # y up -> gravity axis, keeping the handedness
            return torch.from_numpy(np.ascontiguousarray(np.roll(array, axis - 1, -1), dtype=np.float32))

        extra, info = {}, dict(self.info)
        if self.solids:
            solid_offsets = cloth + np.cumsum([0] + [len(s["rest"]) for s in self.solids])
            extra["tets"] = torch.from_numpy(np.concatenate([s["tets"] + o for s, o in zip(self.solids, solid_offsets)]))
            info["tet_material"] = [s["material"] for s in self.solids]
        rest = tensor(np.concatenate(self.rest + [s["rest"] for s in self.solids]))
        positions = tensor(np.concatenate(self.positions + [s["positions"] for s in self.solids]))
        velocity = tensor(np.concatenate(self.velocity + [s["velocity"] for s in self.solids]))
        return Sequence(name, "unit_test", rest, torch.from_numpy(faces), positions, velocity, tensor(body),
                        torch.from_numpy(body_faces), torch.zeros(len(rest), dtype=torch.bool), None, self.dt, self.dt,
                        self.steps, metadata | info | {"vertices": int(len(rest)), "cloth_vertices": cloth,
                                                       "components": len(self.parts),
                                                       "part_faces": [len(p[1]) for p in self.parts]}, **extra)


def _surface_distance(points, vertices, faces):
    """Distance [P] from each point to the closest point of a triangle mesh."""
    a, b, c = (vertices[faces[:, k]][None] for k in range(3))
    p = points[:, None]
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    d00, d01, d11 = (ab * ab).sum(-1), (ab * ac).sum(-1), (ac * ac).sum(-1)
    denominator = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    v = (d11 * d1 - d01 * d2) / denominator
    w = (d00 * d2 - d01 * d1) / denominator
    plane = a + v[..., None] * ab + w[..., None] * ac
    best = np.where((v >= 0) & (w >= 0) & (v + w <= 1), np.linalg.norm(p - plane, axis=-1), np.inf)
    for start, edge in ((a, ab), (a, ac), (b, c - b)):                    # the closest point lies on an edge
        t = np.clip(((p - start) * edge).sum(-1) / np.maximum((edge * edge).sum(-1), 1e-30), 0, 1)
        best = np.minimum(best, np.linalg.norm(p - (start + t[..., None] * edge), axis=-1))
    return best.min(1)


def _place(pieces, rows, origin, heights, *, spins, shifts, strain=None, roll=None, wrinkle=None):
    """World positions of a stack of flat pieces.

    ``rows`` are the unit vectors (first, second, normal) of the stack frame. Layer k lies ``heights[k]``
    above the origin along the normal. ``strain`` = (direction [2], factor) stretches every layer in its
    plane. ``roll`` is a radius: the stack is rolled about the second axis, curling to the normal side,
    each layer on its own radius, so no layer is stretched. ``wrinkle`` = (wave vectors [K, 2], phases [K],
    amplitude) lifts every layer by the same smooth bumps, never below its flat height.
    """
    result = []
    for piece, height, spin, shift in zip(pieces, heights, spins, shifts):
        c, s = math.cos(spin), math.sin(spin)
        flat = piece.vertices @ np.array([[c, s], [-s, c]]) + shift
        if strain is not None:
            direction, factor = strain
            flat = flat + (factor - 1) * (flat @ direction)[:, None] * direction
        if roll is None:
            local = np.stack((flat[:, 0], flat[:, 1], np.full(len(flat), height)), -1)
            if wrinkle is not None:
                waves, phases, amplitude = wrinkle
                local[:, 2] += amplitude * (1 + np.sin(flat @ waves.T + phases).mean(1))
        else:
            radius = roll - height
            angle = flat[:, 0] / radius
            local = np.stack((radius * np.sin(angle), flat[:, 1], roll - radius * np.cos(angle)), -1)
        result.append(origin + local @ rows)
    return result


class UnitTestDataset:
    """Random unit-test scenes; ``sample`` has the interface of ``GarmentDataset.sample``."""

    def __init__(self, config, seed, physics):
        self.config, self.physics = config, physics
        self.queue = []                       # no motion queue; kept for the pool checkpoint
        self.families = [(name, weight) for name, weight in FAMILIES if config.unit_test_solids or name != "solid"]
        self.library = (T.load_library(config.tet_root, config.unit_test_max_degree)
                        if config.unit_test_solids and config.tet_root else [])
        self.grippers, self.G = [], None
        if config.gripper_root:               # the gripper library is a module next to its assets
            spec = importlib.util.spec_from_file_location("nedo_grippers", Path(config.gripper_root) / "grippers.py")
            self.G = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = self.G   # the dataclasses of the module look themselves up there
            spec.loader.exec_module(self.G)
            self.grippers = [self.G.load(str(path)) for path in sorted(Path(config.gripper_root).glob("*.npz"))]

    def sample(self, generator, *, steps, dt):
        seed = int(torch.randint(2 ** 62, (), generator=generator))
        rng = np.random.default_rng(seed)
        names, weights = zip(*self.families)
        family = names[int(rng.choice(len(names), p=np.asarray(weights) / sum(weights)))]
        for attempt in range(20):
            scene = _Scene(rng, steps, dt, self.physics.body_contact_radius, self.physics.gravity)
            if not getattr(self, "_" + family)(scene):
                continue
            if self.config.soma_root is not None:
                if scene.starts_inside(0.0) or not self._load_screen(scene):
                    continue
                scene.info["intentional_preload"] = scene.info.get("prestrain") is not None
                scene.info["generation_attempts"] = attempt + 1
            elif scene.starts_inside(1.25 * self.physics.body_contact_radius):
                continue
            break
        else:
            raise RuntimeError(f"no valid {family} scene after 20 attempts")
        return scene.sequence(f"unit--{family}--{seed:016x}", self.physics.gravity_axis,
                              {"family": family, "scene_seed": seed})

    # ---- shared parts -------------------------------------------------------------------------------

    def _pieces(self, rng, count, size=None):
        limit = self.config.unit_test_max_vertices // count
        pieces = []
        for _ in range(count):
            extent = size or rng.uniform(0.15, 0.7)
            # At least about 15 edges across a piece.
            edge = min(P.log_uniform(rng, 0.005, 0.02), extent / 15)
            piece = random_piece(rng, size=extent, edge=edge, max_vertices=limit)
            while len(piece.vertices) < 150:                             # a narrow piece: refine
                edge *= 0.7
                piece = random_piece(rng, size=extent, edge=edge, max_vertices=limit, outline=piece.outline)
            pieces.append(piece)
        return pieces

    @staticmethod
    def _strain(rng, probability, low, high):
        if rng.uniform() >= probability:
            return None
        direction = rng.normal(size=2)
        return direction / np.linalg.norm(direction), rng.uniform(low, high)

    @staticmethod
    def _wrinkle(rng, probability):
        """Bumps with a slope of at most 0.6: a membrane strain below about 10 %."""
        if rng.uniform() >= probability:
            return None
        length = P.log_uniform(rng, 0.03, 0.3)                           # wavelength [m]
        waves = np.stack([P.unit(rng)[:2] for _ in range(3)]) * 2 * math.pi / length
        return waves, rng.uniform(0, 2 * math.pi, 3), rng.uniform(0.1, 0.6) * length / (2 * math.pi)

    def _support(self, scene, kinds):
        """Add a support and return its top point, unit normal and in-plane half extents (None: curved)."""
        rng = scene.rng
        kind = kinds[int(rng.integers(len(kinds)))]
        if kind == "none":
            scene.ground(FAR)
            return kind, np.zeros(3), np.array([0, 1.0, 0]), None
        scene.ground(0.0)
        up = np.array([0, 1.0, 0])
        if kind == "ground":
            return kind, np.zeros(3), up, np.array([0.2, 0.2])
        if kind in ("table", "ramp"):
            half = np.array([rng.uniform(0.08, 0.4), rng.uniform(0.01, 0.08), rng.uniform(0.08, 0.4)])
            tilt = P.rotations(P.unit(rng, horizontal=True), [math.radians(rng.uniform(5, 35)) if kind == "ramp" else 0.0])[0]
            vertices, faces = P.box(half)
            vertices = vertices @ tilt.T
            centre = np.array([0, -vertices[:, 1].min() + rng.uniform(0.02, 0.5), 0])
            scene.part(kind, vertices + centre, faces)
            # In-plane axes of the top face are the tilted x and z axes: normal = tilted y.
            return kind, centre + tilt @ np.array([0, half[1], 0]), tilt @ up, half[[2, 0]]
        if kind == "sphere":
            radius = rng.uniform(0.04, 0.25)
            vertices, faces = P.sphere(radius, 3)
            centre = np.array([0, radius * rng.uniform(0.6, 1.0) + (rng.uniform(0, 0.3) if rng.uniform() < 0.5 else 0), 0])
        else:                                 # "capsule" or "cylinder", lying
            radius, half = rng.uniform(0.02, 0.12), rng.uniform(0.05, 0.4)
            vertices, faces = (P.capsule if kind == "capsule" else P.cylinder)(radius, half)
            vertices = vertices @ P.rotations(np.array([1.0, 0, 0]), [math.pi / 2])[0].T @ P.rotations(up, [rng.uniform(0, math.pi)])[0].T
            centre = np.array([0, radius * rng.uniform(0.6, 1.0) + (rng.uniform(0, 0.3) if rng.uniform() < 0.5 else 0), 0])
        scene.part(kind, vertices + centre, faces)
        return kind, centre + radius * up, up, None

    def _stack(self, scene, pieces, first_gap):
        """Layer heights above the support: touching (about one contact radius apart) or loose."""
        rng, heights = scene.rng, [first_gap]
        tight = rng.uniform() < 0.6
        for _ in pieces[1:]:
            heights.append(heights[-1] + (self.physics.cloth_contact_radius * rng.uniform(1.0, 1.6) if tight
                                          else P.log_uniform(rng, 0.004, 0.05)))
        return heights

    # ---- families -----------------------------------------------------------------------------------

    def _drop(self, scene):
        rng = scene.rng
        kind, top, normal, half = self._support(scene, ("ground", "ground", "table", "ramp", "sphere", "capsule", "cylinder", "none"))
        count = int(rng.choice((1, 2, 3), p=(0.55, 0.3, 0.15)))
        pieces = self._pieces(rng, count)
        extent = max(np.abs(p.vertices).max() for p in pieces)
        spins = rng.uniform(0, 2 * math.pi, count)
        shifts = rng.uniform(-0.3, 0.3, (count, 2)) * extent * (rng.uniform() < 0.5)
        strain = self._strain(rng, 0.15, 0.8, 1.5)
        parallel = kind != "none" and rng.uniform() < 0.65
        resting = parallel and rng.uniform() < 0.45
        fall = 0.0 if resting else rng.uniform(0, 0.6)                 # height already fallen [m]
        velocity = np.array([0, -math.sqrt(2 * scene.gravity * fall), 0])
        if parallel:
            rows = P.frame(normal)
            gap = scene.radius * rng.uniform(0.95, 1.5) if resting else P.log_uniform(rng, 0.003, 0.3)
            heights = self._stack(scene, pieces, gap)
            reach = (half + 0.4 * extent) if half is not None else np.full(2, 0.3 * extent)
            origin = top + (rng.uniform(-1, 1, 2) * reach) @ rows[:2]
            roll = None
            if rng.uniform() < 0.3:                                    # curl away from the support
                roll = max(P.log_uniform(rng, 0.04, 1.0), 2.0 * extent / (0.9 * math.pi) + heights[-1] + 0.005)
            wrinkle = self._wrinkle(rng, 0.0 if roll is not None else 0.3)
            positions = _place(pieces, rows, origin, heights, spins=spins, shifts=shifts, strain=strain, roll=roll,
                               wrinkle=wrinkle)
            if resting and rng.uniform() < 0.4:                        # slide along the support
                angle = rng.uniform(0, 2 * math.pi)
                velocity = rng.uniform(0.2, 2.5) * (math.cos(angle) * rows[0] + math.sin(angle) * rows[1])
        else:
            rows = P.random_rotation(rng)
            heights = self._stack(scene, pieces, 0.0)
            roll = None
            if rng.uniform() < 0.4:
                roll = (1 if rng.uniform() < 0.5 else -1) * max(P.log_uniform(rng, 0.04, 1.0), 2.0 * extent / (0.9 * math.pi) + heights[-1] + 0.005)
            if roll is not None and roll < 0:                          # curl to the other side
                rows = rows * np.array([[1], [-1], [-1]])
                roll = -roll
            wrinkle = self._wrinkle(rng, 0.0 if roll is not None else 0.3)
            positions = _place(pieces, rows, np.zeros(3), heights, spins=spins, shifts=shifts, strain=strain, roll=roll,
                               wrinkle=wrinkle)
            lowest = min(p[:, 1].min() for p in positions)
            highest = max(part[0][0, :, 1].max() for part in scene.parts) if kind != "none" else 0.0
            origin = np.array([rng.uniform(-0.2, 0.2), highest + P.log_uniform(rng, 0.003, 0.3) - lowest, rng.uniform(-0.2, 0.2)])
            positions = [p + origin for p in positions]
            velocity = velocity + rng.uniform(0, 1.5) * P.unit(rng, horizontal=True) * (rng.uniform() < 0.5)
        if kind != "none" and min(p[:, 1].min() for p in positions) < 0.5 * scene.radius:
            return False                                               # an overhang below the ground
        spin = rng.uniform(0, 10) * P.unit(rng) if not parallel and rng.uniform() < 0.5 else np.zeros(3)
        centre = np.concatenate(positions).mean(0)
        for piece, position in zip(pieces, positions):
            scene.cloth(piece, position, velocity + np.cross(spin, position - centre))
        scene.info |= {"support": kind, "start": "resting" if resting else "falling", "rolled": roll is not None,
                       "wrinkled": wrinkle is not None, "prestrain": None if strain is None else float(strain[1])}
        if not parallel and kind == "none" and rng.uniform() < 0.5:
            self._flying_pusher(scene, centre, extent)
        return True

    def _flying_pusher(self, scene, target, extent):
        """A collider that flies through falling cloth."""
        rng = scene.rng
        vertices, faces, size = self._pusher_shape(rng)
        direction, speed = P.unit(rng), P.log_uniform(rng, 0.3, 3.0)
        start = target - direction * (speed * rng.uniform(0, 0.6) * scene.duration + size + extent)
        scene.part("pusher", vertices @ P.random_rotation(rng).T + start, faces,
                   shift=direction * speed * scene.times[:, None])
        scene.info["pushers"] += 1

    @staticmethod
    def _pusher_shape(rng, flat=False):
        """Mesh of a pusher and its bounding radius. ``flat`` asks for a flat bottom."""
        kind = int(rng.integers(2 if flat else 4))
        if kind == 0:
            half = rng.uniform(0.01, 0.05, 3)
            return *P.box(half), float(np.linalg.norm(half))
        if kind == 1:
            radius, half = rng.uniform(0.01, 0.05), rng.uniform(0.005, 0.04)
            return *P.cylinder(radius, half), math.hypot(radius, half)
        if kind == 2:
            radius = rng.uniform(0.01, 0.05)
            return *P.sphere(radius, 2), radius
        radius, half = rng.uniform(0.008, 0.03), rng.uniform(0.02, 0.1)
        return *P.capsule(radius, half), radius + half

    def _push(self, scene):
        rng = scene.rng
        kind, top, normal, half = self._support(scene, ("ground", "ground", "table"))
        count = int(rng.choice((1, 2, 3), p=(0.6, 0.3, 0.1)))
        pieces = self._pieces(rng, count)
        extent = max(np.abs(p.vertices).max() for p in pieces)
        first = scene.radius * rng.uniform(0.95, 1.3)
        heights = [first + k * self.physics.cloth_contact_radius * 1.1 for k in range(count)]         # a tight stack
        wrinkle = self._wrinkle(rng, 0.3)
        rows = P.frame(normal)
        reach = half + 0.3 * extent if kind == "table" else np.full(2, 0.2)
        origin = top + (rng.uniform(-1, 1, 2) * reach) @ rows[:2]
        positions = _place(pieces, rows, origin, heights, spins=rng.uniform(0, 2 * math.pi, count),
                           shifts=rng.uniform(-0.2, 0.2, (count, 2)) * extent, wrinkle=wrinkle)
        if min(p[:, 1].min() for p in positions) < 0.5 * scene.radius:
            return False
        for piece, position in zip(pieces, positions):
            scene.cloth(piece, position, np.zeros(3))
        full = heights[-1] + scene.radius                               # a bottom at this height just touches
        up = np.array([0, 1.0, 0])
        modes = []
        for _ in range(int(rng.choice((1, 2), p=(0.65, 0.35)))):
            mode = ("wipe", "poke", "twist")[int(rng.choice(3, p=(0.5, 0.3, 0.2)))]
            vertices, faces, size = self._pusher_shape(rng, flat=mode == "twist")
            if mode != "twist":
                vertices = vertices @ (P.random_rotation(rng).T if rng.uniform() < 0.5 else np.eye(3))
            # Aim at a cloth vertex that lies on the support.
            where = positions[-1]
            if kind == "table":
                local = (where - top) @ rows[:2].T
                where = where[(np.abs(local) < half - size).all(1)]
                if not len(where):
                    return False
            target = where[int(rng.integers(len(where)))]
            press = top[1] + full * rng.uniform(0.25, 1.1)              # height of the bottom while it presses
            direction, speed = P.unit(rng, horizontal=True), P.log_uniform(rng, 0.05, 1.5)
            lead = max(rng.uniform(-0.2, 0.7), 0.0) * scene.duration     # time until it reaches the target
            travel = P.profile(rng, scene.times)
            rotation, down, height = None, P.log_uniform(rng, 0.05, 1.5), press
            if mode == "wipe":
                start = target - direction * speed * lead
                shift = direction * speed * travel[:, None]
            elif mode == "poke":
                start = target.copy()
                height = press + down * lead
                shift = direction * 0.2 * speed * np.maximum(scene.times - lead, 0)[:, None]
            else:                                                       # press and turn about the vertical axis
                start = target.copy()
                rotation = P.rotations(up, rng.uniform(1, 12) * (1 if rng.uniform() < 0.5 else -1) * travel)
                shift = direction * 0.3 * speed * travel[:, None]
            # Start above every bump of the cloth under the pusher, then come down to the pressing height.
            cloth = np.concatenate(positions)
            under = cloth[np.linalg.norm(cloth[:, [0, 2]] - start[[0, 2]], axis=1) < size + 0.01]
            if len(under):
                height = max(height, under[:, 1].max() + scene.radius)
            start[1] = press
            shift = shift + up * (np.maximum(height - down * scene.times, press) - press)[:, None]
            placed = vertices + start - np.array([0, vertices[:, 1].min(), 0])
            scene.part("pusher", placed, faces, rotation=rotation, pivot=np.array([start[0], 0, start[2]]), shift=shift)
            scene.info["pushers"] += 1
            modes.append(mode)
        scene.info |= {"support": kind, "start": "resting", "modes": modes, "wrinkled": wrinkle is not None}
        return True

    # ---- solids -------------------------------------------------------------------------------------

    def _tet_material(self, scene, vertices, tets, size):
        """Fields of a TetMaterial and its stiffness number S = E * timestep^2 / (density * L^2)."""
        rng = scene.rng
        corners = vertices[tets]
        volume = float(np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])).sum() / 6)
        density = min(P.log_uniform(rng, *self.config.unit_test_tet_density_range), 1.5 / volume)   # at most 1.5 kg
        unit = density * T.mean_edge(vertices, tets) ** 2 / scene.dt ** 2            # Pa for one stiffness number
        low, high = self.config.unit_test_tet_stiffness_range
        low = max(low, scene.gravity * size * density / (0.3 * unit))                 # strain under its own weight <= 0.3
        number = P.log_uniform(rng, low, high) if low < high else high
        ratio = rng.uniform(0.2, 0.49)
        modulus = number * unit
        shortest, longest = self.config.unit_test_tet_damping_time_range
        if self.config.unit_test_tet_damped_number_max is not None:
            longest = max(shortest, min(longest, self.config.unit_test_tet_damped_number_max * scene.dt / number))
        damping = 0.5 * P.log_uniform(rng, shortest, longest) * modulus / (2 * (1 + ratio))   # every solid has damping
        return {"density": density, "young_modulus": modulus, "poisson_ratio": ratio, "damping": damping}, number

    @staticmethod
    def _volume(solid):
        corners = solid["rest"][solid["tets"]]
        return float(np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])).sum() / 6)

    def _balance_stack(self, scene, normal):
        """Keep moderate loads. Restack extreme towers without changing the gaps or total height."""
        masses = [self._volume(s) * s["material"]["density"] for s in scene.solids]
        if not any(sum(masses[i + 1:]) > 10 * m for i, m in enumerate(masses)):
            return
        order = sorted(range(len(masses)), key=masses.__getitem__, reverse=True)
        projections = [s["positions"] @ normal for s in scene.solids]
        gaps = [projections[0].min()] + [b.min() - a.max() for a, b in pairwise(projections)]
        centres = [s["positions"].mean(0) for s in scene.solids]
        height = 0.0
        for slot, i in enumerate(order):
            shift = centres[slot] - centres[i]
            shift += normal * (height + gaps[slot] - projections[i].min() - shift @ normal)
            scene.solids[i]["positions"] += shift
            height += gaps[slot] + np.ptp(projections[i])
        scene.solids = [scene.solids[i] for i in order]
        scene.info["solids"] = [scene.info["solids"][i] for i in order]
        scene.info["stack_order"] = order

    def _load_screen(self, scene):
        """Draw E conditional on a bound on self weight, overburden and available impact energy.

        Solids are placed bottom first. Charge all upper masses to each lower body, even if they
        later miss. Volume / longest dimension is an area proxy, not a local contact stress.
        """
        mass_above = impact = 0.0
        floor = scene.info.get("support_y")
        if scene.info.get("cloth") == "over":
            # 1 kg/m^2 is the maximum cloth density in the v3 recipe.
            for rest, faces, x, velocity in zip(scene.rest, scene.faces, scene.positions, scene.velocity, strict=True):
                a, b, c = rest[faces].transpose(1, 0, 2)
                mass = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
                mass_above += mass
                travel = max(0.0, float(x[:, 1].min()) - floor)
                impact += mass * (float(np.square(velocity[0]).sum()) + 2 * scene.gravity * travel)
        for solid, info in reversed(list(zip(scene.solids, scene.info["solids"], strict=True))):
            material = solid["material"]
            volume = self._volume(solid)
            size = float(np.ptp(solid["rest"], axis=0).max())
            mass = volume * material["density"]
            if floor is not None:
                travel = max(0.0, float(solid["positions"][:, 1].min()) - floor)
                speed2 = float(np.square(solid["velocity"][0]).sum()) + 2 * scene.gravity * travel
                impact += mass * speed2
            stress = (mass + mass_above) * scene.gravity * size / volume
            unit = material["density"] * info["mean_edge"] ** 2 / scene.dt ** 2
            low, high = self.config.unit_test_tet_stiffness_range
            old_low = max(low, scene.gravity * size * material["density"] / (0.3 * unit))
            low = max(low, stress / (0.1 * unit), impact / (0.1 * volume * unit))
            if low > high:
                return False
            # Reuse the original quantile, so raising the lower bound never softens a sample.
            fraction = 1.0
            if old_low < high:
                fraction = np.clip(math.log(info["S"] / old_low) / math.log(high / old_low), 0, 1)
            number = float(low * (high / low) ** fraction)
            modulus = number * unit
            lo, hi = self.config.unit_test_tet_damping_time_range
            cap = self.config.unit_test_tet_damped_number_max
            if cap is not None:
                hi = max(lo, min(hi, cap * scene.dt / number))
            divisor = 4 * (1 + material["poisson_ratio"])
            time = material["damping"] * divisor / material["young_modulus"]
            damping = min(hi, max(lo, time)) * modulus / divisor
            material.update(young_modulus=modulus, damping=damping)
            info.update(material, S=number, mass_above=float(mass_above), gravity_load=float(stress / modulus),
                        impact_load=float(impact / (volume * modulus)))
            mass_above += mass
        return True

    def _add_solid(self, scene, vertices, tets, name, positions, velocity):
        size = float((vertices.max(0) - vertices.min(0)).max())
        material, number = self._tet_material(scene, vertices, tets, size)
        scene.solid(name, vertices, tets, positions, velocity, material, number)

    def _solid(self, scene):
        rng = scene.rng
        kind, top, normal, half = self._support(scene, ("ground", "ground", "ground", "table", "ramp"))
        rows = P.frame(normal)
        budget = self.config.unit_test_max_vertices
        resting = rng.uniform() < 0.5
        fall = 0.0 if resting else rng.uniform(0, 0.5)
        velocity = np.array([0, -math.sqrt(2 * scene.gravity * fall), 0])
        reach = 0.5 * half if kind != "ground" else np.full(2, 0.1)
        centre = top + (rng.uniform(-1, 1, 2) * reach) @ rows[:2]
        # A cloth piece under the solids lies on the support.
        under = rng.uniform() < 0.25
        level = 0.0                                                      # height above the support, along its normal
        cloth = []
        if under:
            piece = self._pieces(rng, 1, size=rng.uniform(0.2, 0.6))[0]
            budget -= len(piece.vertices)
            level = scene.radius * rng.uniform(0.95, 1.3)
            cloth.append((piece, _place([piece], rows, centre, [level], spins=[rng.uniform(0, 2 * math.pi)],
                                        shifts=[np.zeros(2)])[0], np.zeros(3)))
            level += self.physics.cloth_contact_radius
        # A tower of one to three solids: each starts above the one before, so nothing starts in contact overlap.
        count = int(rng.choice((1, 2, 3), p=(0.45, 0.35, 0.2)))
        placed = []
        for index in range(count):
            vertices, tets, name = T.random_solid(rng, self.library, size=P.log_uniform(rng, 0.05, 0.25),
                                                  max_vertices=max(budget // (count - index), 300))
            budget -= len(vertices)
            turned = vertices @ P.random_rotation(rng).T
            local = turned @ rows.T                                       # third coordinate: along the support normal
            gap = scene.radius * rng.uniform(1.0, 1.4) if resting else P.log_uniform(rng, 0.003, 0.15)
            offset = rng.uniform(-0.5, 0.5, 2) * (0.0 if index == 0 else float(np.ptp(local[:, :2], 0).min()))
            local = local + np.array([offset[0], offset[1], level + gap - local[:, 2].min()])
            level = local[:, 2].max()
            positions = centre + local @ rows
            placed.append(positions)
            self._add_solid(scene, vertices, tets, name, positions, velocity)
        if self.config.soma_root is not None and count > 1:
            self._balance_stack(scene, normal)
            placed = [solid["positions"] for solid in scene.solids]
        if not under and rng.uniform() < 0.35:                           # a cloth piece falls over the solids
            piece = self._pieces(rng, 1, size=rng.uniform(0.2, 0.6))[0]
            height = level + P.log_uniform(rng, 0.003, 0.1)
            cloth.append((piece, _place([piece], rows, centre, [height], spins=[rng.uniform(0, 2 * math.pi)],
                                        shifts=[rng.uniform(-0.05, 0.05, 2)])[0], velocity))
            level = height
        if self.config.soma_root is not None:
            scene.info["support_y"] = float(top[1])
        everything = np.concatenate(placed + [c[1] for c in cloth])
        if everything[:, 1].min() < 0.5 * scene.radius:
            return False
        for piece, positions, speed in cloth:
            scene.cloth(piece, positions, speed)
        action = "none"
        choice = rng.uniform()
        if choice < 0.3:                                                 # a pusher hits the lowest solid from the side
            target = placed[0]
            vertices, faces, size = self._pusher_shape(rng)
            direction, speed = P.unit(rng, horizontal=True), P.log_uniform(rng, 0.1, 1.5)
            aim = target.mean(0)
            aim[1] = target[:, 1].min() + rng.uniform(0.3, 0.9) * np.ptp(target[:, 1])
            reach = float(np.linalg.norm(target - target.mean(0), axis=1).max())
            start = aim - direction * (speed * rng.uniform(0, 0.5) * scene.duration + reach + size + 0.005)
            start[1] = max(start[1], top[1] + size + 0.005)              # above the support
            scene.part("pusher", vertices @ P.random_rotation(rng).T + start, faces,
                       shift=direction * speed * P.profile(rng, scene.times, "constant")[:, None])
            scene.info["pushers"] += 1
            action = "push"
        elif choice < 0.5 and kind == "ground":                          # a plate presses the tower from above
            extent = float(np.abs(everything[:, [0, 2]] - centre[[0, 2]]).max()) + 0.03
            vertices, faces = P.box((extent, 0.01, extent))
            height = everything[:, 1].max() + scene.radius + 0.01
            depth = rng.uniform(0.1, 0.5) * (everything[:, 1].max() - top[1])
            travel = P.limit(P.log_uniform(rng, 0.05, 1.0) * np.abs(P.profile(rng, scene.times)), depth)
            scene.part("pusher", vertices + np.array([centre[0], height, centre[2]]), faces,
                       shift=-np.array([0, 1.0, 0]) * travel[:, None])
            scene.info["pushers"] += 1
            action = "squeeze"
        scene.info |= {"support": kind, "start": "resting" if resting else "falling", "action": action,
                       "cloth": "under" if under else ("over" if cloth else "none")}
        return True

    # ---- holders ------------------------------------------------------------------------------------

    def _gripper(self, scene, asset, point, inward, normal, half_gap, close):
        """Frames [T, V, 3] of a gripper that pinches at ``point``: pads at +-``half_gap`` along ``normal``.

        The gripper comes from outside, along ``inward``. It starts ``close`` = (extra opening [m], time [s])
        more open and closes in that time; None if the gripper cannot open that far.
        """
        G = self.G
        final = max(2 * half_gap, asset.closed_gap_m)
        if final + close[0] > 0.95 * asset.opening_m:
            return None
        u_closed, u_open = G.u_for_gap(asset, final), G.u_for_gap(asset, final + close[0])
        links = G.link_transforms(asset, G.joint_values(asset, np.float64(u_closed)))
        pads = [links[asset.pad_link[k], :3, :3] @ asset.pad_point[k] + links[asset.pad_link[k], :3, 3] for k in (0, 1)]
        across = (pads[1] - pads[0]) / max(np.linalg.norm(pads[1] - pads[0]), 1e-9)
        approach = asset.tool[:3, 2] - across * (asset.tool[:3, 2] @ across)
        approach /= np.linalg.norm(approach)
        local = np.stack((approach, np.cross(across, approach), across), 1)        # columns, right-handed
        world = np.stack((inward, np.cross(normal, inward), normal), 1)
        root = np.eye(4)
        root[:3, :3] = world @ local.T
        root[:3, 3] = point - root[:3, :3] @ (0.5 * (pads[0] + pads[1]))
        share = np.clip(scene.times / max(close[1], 1e-9), 0, 1) if close[0] > 0 else np.ones(len(scene.times))
        return np.asarray(G.vertices(asset, u_open + (u_closed - u_open) * share, root), np.float64)

    def _clamp(self, scene):
        rng = scene.rng
        steps = len(scene.times)
        bar = self.config.unit_test_solids and rng.uniform() < 0.3
        rows = P.random_rotation(rng) if rng.uniform() < 0.5 else P.frame(
            np.array([0, 1.0, 0]) if rng.uniform() < 0.6 else P.unit(rng, horizontal=True))
        normal, strain = rows[2], None
        if bar:                                                          # a solid bar, held at its two ends
            length = P.log_uniform(rng, 0.1, 0.4)
            thick = length * rng.uniform(0.12, 0.35)
            shape = "box" if rng.uniform() < 0.7 else "cylinder"
            cells = P.log_uniform(rng, 6, 14)
            for _ in range(20):
                vertices, tets, name = T.random_block(rng, size=length, edge=max(length / cells, T.MEAN_EDGE), shape=shape)
                extent = np.ptp(vertices, 0)
                order = np.argsort(-extent)
                local = vertices[:, order] * np.array([1, 1, thick / max(extent[order[2]], 1e-9)])
                local = local * np.array([1, min(1.0, 2 * thick / max(np.ptp(local[:, 1]), 1e-9)), 1])
                grow = T.too_fine(local, tets)                           # the squeeze to the bar thickness refines it
                if extent[order[1]] < 0.5 * length and grow <= 1:
                    break
                cells = max(cells / max(grow, 1.0), 3.0)
            if np.linalg.det(local[tets][:, 1:] - local[tets][:, :1]).min() < 0:  # the axis order mirrored the solid
                tets = tets[:, [0, 2, 1, 3]]
            rest, edge = local, T.mean_edge(local, tets)
            positions = local @ rows
            count, axis, mode_weights = 2, np.array([1.0, 0]), (0.3, 0.2, 0.25, 0.15, 0.1)
            ends = [np.array([0.5 * np.ptp(local[:, 0]) * side, 0, 0]) for side in (1, -1)]
            anchors = [(end @ rows, -end[:2] / np.linalg.norm(end[:2])) for end in ends]
            press = scene.radius * rng.uniform(0.5, 2.0)                 # how far the jaws press into the contact barrier
            if self.config.soma_root is not None:
                press = scene.radius * rng.uniform(0.1, 0.4)
            half_gap = 0.5 * np.ptp(local[:, 2]) + scene.radius - press
            width_range = (np.ptp(local[:, 1]), 1.3 * np.ptp(local[:, 1]))
        else:
            piece = self._pieces(rng, 1, size=rng.uniform(0.15, 0.6))[0]
            flat, edge = piece.vertices, piece.mean_edge
            count = int(rng.choice((1, 2, 3, 4), p=(0.3, 0.5, 0.1, 0.1)))
            phase = rng.uniform(0, 2 * math.pi)
            directions = np.array([[math.cos(phase + 2 * math.pi * k / count), math.sin(phase + 2 * math.pi * k / count)]
                                   for k in range(count)])
            axis, mode_weights = directions[0], (0.35, 0.15, 0.2, 0.1, 0.2)
            if count == 2 and rng.uniform() < 0.5:                       # start stretched or compressed
                strain = (axis, rng.uniform(1.0, 1.35) if rng.uniform() < 0.8 else rng.uniform(0.85, 1.0))
            positions = _place([piece], rows, np.zeros(3), [0.0], spins=[0.0], shifts=[np.zeros(2)], strain=strain)[0]
            placed = positions @ rows.T                                   # stretched flat coordinates (third is 0)
            anchors = []
            for direction in directions:
                anchor = piece.boundary[int(np.argmax(flat[piece.boundary] @ direction))]
                anchors.append((positions[anchor], -placed[anchor, :2] / max(np.linalg.norm(placed[anchor, :2]), 1e-9)))
            half_gap = 0.5 * scene.radius * rng.uniform(-1.0, 1.5)        # below one radius the jaws squeeze
            if self.config.soma_root is not None:
                half_gap = scene.radius * rng.uniform(0.65, 0.95)
            width_range = (0.02, 0.6 * np.abs(flat).max() * 2)
        mode = "shake" if count != 2 else ("stretch", "compress", "twist", "shear", "shake")[int(rng.choice(5, p=mode_weights))]
        # Holders: plates, rods, or one gripper asset for all clamps of the scene.
        holder = "gripper" if self.grippers and rng.uniform() < 0.5 else ("rods" if rng.uniform() < 0.3 else "plates")
        asset = self.grippers[int(rng.integers(len(self.grippers)))] if holder == "gripper" else None
        close = (0.0, 0.0)
        if asset is not None and rng.uniform() < 0.5:                     # the gripper closes first
            extra = rng.uniform(0.003, 0.03)
            close = (extra, extra / P.log_uniform(rng, 0.1, 1.0))
        clamps = []
        for point, inward in anchors:
            depth = max(rng.uniform(0.015, 0.04), 2.5 * edge)
            width = max(P.log_uniform(rng, *width_range), 2.5 * edge)
            jaw_rows = np.stack((inward[0] * rows[0] + inward[1] * rows[1], -inward[1] * rows[0] + inward[0] * rows[1], normal))
            centre = point + jaw_rows[0] * depth * rng.uniform(0.2, 0.5)
            jaws = None
            if asset is not None:
                frames = self._gripper(scene, asset, point + jaw_rows[0] * rng.uniform(0.005, 0.015), jaw_rows[0], normal,
                                       half_gap, close)
                if frames is not None:
                    jaws, centre = [("gripper", frames, asset.faces.astype(np.int64))], frames[-1].mean(0) * 0 + point
            if jaws is None:
                size = rng.uniform(0.004, 0.012)
                jaws = []
                for side in (1, -1):
                    vertices, faces = P.capsule(size, width / 2) if holder == "rods" else P.box((depth / 2, width / 2, size))
                    jaws.append(("jaw", vertices @ jaw_rows + centre + side * (half_gap + size) * normal, faces))
            clamps.append({"pivot": centre, "jaws": jaws})
        used = sorted({kind for clamp in clamps for kind, _, _ in clamp["jaws"]})
        span = float(np.linalg.norm(clamps[0]["pivot"] - clamps[-1]["pivot"])) if count > 1 else 0.0
        shifts = [np.zeros((steps, 3)) for _ in clamps]
        spins = [None] * count
        world_axis = axis[0] * rows[0] + axis[1] * rows[1]
        speed = P.log_uniform(rng, 0.02, 1.5)
        moving = np.maximum(scene.times - close[1], 0.0)                  # the motion starts when the grippers are closed
        travel = P.profile(rng, moving)
        if mode in ("stretch", "compress"):
            cap = span * (rng.uniform(0.1, 0.6) if mode == "stretch" else rng.uniform(0.1, 0.5))
            move = P.limit(speed * travel, cap) * (1 if mode == "stretch" else -1)
            share = rng.uniform(0, 1)                                    # how the two clamps share the motion
            shifts[0] = shifts[0] + world_axis * (share * move)[:, None]
            shifts[1] = shifts[1] - world_axis * ((1 - share) * move)[:, None]
        elif mode == "twist":
            spins[1] = P.rotations(world_axis, P.limit(rng.uniform(1, 12) * travel, rng.uniform(0.5, 2) * math.pi))
        elif mode == "shear":
            across = normal if rng.uniform() < 0.5 else np.cross(normal, world_axis)
            shifts[0] = shifts[0] + across * P.limit(speed * travel, 0.5 * max(span, 0.05))[:, None]
        # Height above the ground: near (the piece can touch it) or no ground.
        near = rng.uniform() < 0.5
        # A motion of the whole rig: always for "shake", sometimes on top of the others. Near the ground
        # the rig only moves level, so no clamp is driven into the ground.
        rig_shift, rig_rotation = np.zeros((steps, 3)), None
        if mode == "shake" or rng.uniform() < 0.3:
            rig_shift = P.unit(rng, horizontal=near) * (P.log_uniform(rng, 0.05, 2.0) * P.profile(rng, moving))[:, None]
            if not near and rng.uniform() < 0.3:
                rig_rotation = P.rotations(P.unit(rng), rng.uniform(0.5, 6) * P.profile(rng, moving))
        centre = positions.mean(0)

        def rig(frames):
            """Apply the rig motion to frames [t, B, 3], t <= steps."""
            if rig_rotation is not None:
                frames = np.einsum("tij,tbj->tbi", rig_rotation[:len(frames)], frames - centre) + centre
            return frames + rig_shift[:len(frames), None]

        every = np.concatenate([positions] + [(j[1][0] if j[1].ndim == 3 else j[1]) for c in clamps for j in c["jaws"]])
        low = every[:, 1].min()
        lift = np.array([0, (rng.uniform(0.02, 0.6) if near else 1.0) - low, 0])
        scene.ground(0.0 if near else FAR)
        support = "ground" if near else "none"
        if near and not bar and holder != "gripper" and rng.uniform() < 0.3:   # an obstacle right under the piece
            radius = min(rng.uniform(0.03, 0.15), 0.45 * (low + lift[1]))
            if radius > 0.01:
                vertices, faces = P.sphere(radius, 3)
                under = positions[int(rng.integers(len(positions)))] + lift
                # Below the lowest point of the whole piece: nothing starts inside the obstacle.
                scene.part("sphere", vertices + np.array([under[0], low + lift[1] - radius - rng.uniform(0.003, 0.05), under[2]]), faces)
                support = "ground+sphere"
        velocity = (rig(np.broadcast_to(positions, (2, *positions.shape)))[1] - positions) / scene.dt
        if bar:
            self._add_solid(scene, rest, tets, f"bar ({shape})", positions + lift, velocity)
        else:
            scene.cloth(piece, positions + lift, velocity)
        for clamp, shift, spin in zip(clamps, shifts, spins):
            for kind, vertices, faces in clamp["jaws"]:
                frames = vertices if vertices.ndim == 3 else np.broadcast_to(vertices, (steps, *vertices.shape))
                if spin is not None:
                    frames = np.einsum("tij,tbj->tbi", spin, frames - clamp["pivot"]) + clamp["pivot"]
                scene.frames(kind, rig(frames + shift[:, None]) + lift, faces)
        scene.info["clamps"] = count
        if asset is not None and "gripper" in used:
            scene.info["grippers"] = [asset.name] * count
        scene.info |= {"support": support, "start": "held", "mode": mode, "holder": "+".join(used), "object": "bar" if bar else "cloth",
                       "half_gap": float(half_gap), "closing": close[0] > 0,
                       "prestrain": None if strain is None else float(strain[1])}
        return True
