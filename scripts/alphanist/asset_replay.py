# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Replay native MuJoCo substeps from different joint layouts in mixed AlphaNIST training."""

import hashlib
import json

import numpy as np
import torch
import warp as wp
from embodied import A8_BUDGETS
from joint_optimizer import SharedJointOptimizer
from mixed import NativeWindow

from newton_neural.nedo import SolverNeDOReduced


class RecordedProblem:
    """Bind the existing reduced objective to assembled rows. No geometry or collision pass is needed."""

    _start = SolverNeDOReduced._start
    _objective = SolverNeDOReduced._objective
    _refresh_constraints = SolverNeDOReduced._refresh_constraints
    _commit_direct = SolverNeDOReduced._commit_direct

    def __init__(self, xml, capacity, worlds, network, device, *, nnz=None):
        import mujoco
        import mujoco_warp as mjw
        from mujoco_warp._src import solver

        self.device = device
        self._native = solver
        mj = self.mj_model = mujoco.MjModel.from_xml_string(xml)
        roots = mj.body_rootid[mj.jnt_bodyid]
        trees = {}
        for root, kind in zip(roots, mj.jnt_type, strict=True):
            trees.setdefault(int(root), []).append(("free", "ball", "slide", "hinge")[kind])
        _, width, hidden, _, _ = network.metadata["layout"]
        opt = self.optimizer = SharedJointOptimizer(
            list(trees.values()),
            width=width,
            mlp_width=hidden,
            absolute_scale=True,
            previous_scale=True,
            scale_by="embodiment",
            acceleration_scale=True,
        )
        if mj.nv > 60 or nnz is not None:
            mj.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
        self.mjw_model = mjw.put_model(mj)
        # MJWarp requires sparse storage above 60 DOFs. A full-width row is a valid CSR row.
        self.recorded_elliptic = mj.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
        sparse = self.mjw_model.is_sparse
        d = self.mjw_data = mjw.make_data(
            mj,
            nworld=worlds,
            nconmax=capacity if self.recorded_elliptic else 1,
            njmax=capacity,
            njmax_nnz=(nnz or capacity * mj.nv) if sparse else None,
        )
        if sparse and nnz is None:
            wp.to_torch(d.efc.J_rownnz).fill_(mj.nv)
            wp.to_torch(d.efc.J_rowadr)[:, :capacity] = (
                torch.arange(capacity, device=wp.device_to_torch(device)) * mj.nv
            )
            wp.to_torch(d.efc.J_colind)[:, 0, : capacity * mj.nv] = torch.arange(
                mj.nv, device=wp.device_to_torch(device)
            ).repeat(capacity)
        self._context = solver.create_solver_context(self.mjw_model, d)
        self._init_dof = solver._solve_init_dof(True, False, True)
        self._gradient = wp.empty_like(d.qacc)
        self._cost = wp.empty(worlds, dtype=wp.float64, device=device)
        self.last_residual = wp.to_torch(self._gradient)
        self.last_cost = wp.to_torch(self._cost)
        self._acceleration = wp.to_torch(d.qacc)
        opt.weights = network
        opt.bind(self)
        opt.frozen = torch.zeros(worlds, dtype=torch.bool, device=opt.log.device)


class RecordedWindow(NativeWindow):
    """Gather packed rows from recorded sequences, retaining MJWarp's padded destination strides."""

    def __init__(self, problem, arrays, ids):
        self.shadow = problem
        d = problem.mjw_data
        device = problem._acceleration.device
        self.world = torch.arange(d.nworld, device=device)
        length = len(A8_BUDGETS)
        self.resets = torch.zeros((length, d.nworld), device=device, dtype=torch.bool)
        self.resets[0] = True
        self.fields = []
        order = ids[None, :] * length + np.arange(length)[:, None]
        for name in ("ne", "nf", "nefc", "M", "qpos", "qacc_warmstart", "qacc_smooth", "qfrc_smooth"):
            dst = wp.to_torch(getattr(d, name))
            self.fields.append((None, torch.as_tensor(arrays[name][order], device=device), dst))
        counts = arrays["nefc"]
        ends = counts.cumsum(dtype=np.int64)
        rows = np.arange(int(counts.max()))
        indices = (ends - counts)[order, None] + rows
        indices[rows >= counts[order, None]] = 0
        self.indices = torch.as_tensor(indices, device=device)
        if "independent" in arrays:
            self.resets.fill_(True)
        self.contacts = []
        if getattr(problem, "recorded_elliptic", False):
            # One possible cone header per constraint row. The id of each tangent row
            # points at its normal. Padded headers are never referenced.
            n = len(rows)
            count = n * d.nworld
            d.nacon.fill_(count)
            wp.to_torch(d.contact.efc_address)[:count, 0].copy_(torch.arange(n, device=device).repeat(d.nworld))
            self.offsets = (self.world[:, None] * n).int()
            self.contact_id = wp.to_torch(d.efc.id)[:, :n]
            self.bases = torch.as_tensor(arrays["base"], device=device)
            for name in ("dim", "friction"):
                dst = wp.to_torch(getattr(d.contact, name))[:count]
                self.contacts.append((torch.as_tensor(arrays[name], device=device), dst))
        self.rows = []
        for name in ("type", "D", "aref", "frictionloss", "J"):
            dst = wp.to_torch(getattr(d.efc, name))
            dst.zero_()
            if name == "J" and problem.mjw_model.is_sparse:
                nv = problem.mj_model.nv
                dst = dst[:, 0, : len(rows) * nv].view(d.nworld, len(rows), nv)
            self.rows.append((torch.as_tensor(arrays[name], device=device), dst))

    def load(self, frame, starting):
        ids = self.indices[frame, self.world]
        if self.contacts:
            self.contact_id.copy_(self.offsets + self.bases[ids])
            for src, dst in self.contacts:
                dst.copy_(src[ids].flatten(0, 1))
        for src, dst in self.rows:
            if src.ndim == 2:
                dst[:, : ids.shape[1], : src.shape[1]].copy_(src[ids])
            else:
                dst[:, : ids.shape[1]].copy_(src[ids])
        super().load(frame, starting)


# Each slot has four supplemental worlds per AlphaNIST world.
_MANIPULATION_SLOTS = (
    "assets",
    "solo",
    "team",
    "shared",
    "assets",
    "solo",
    "transfer",
    "mechanisms",
    "assets",
    "solo",
    "team",
    "contact",
    "assets",
    "solo",
    "shared",
    "hammer",
)


_SHARED_SLOTS = (
    "assets",
    "fr3",
    "hands",
    "solo",
    "assets",
    "team",
    "interaction",
    "shared",
    "assets",
    "rest",
    "fr3",
    "hammer",
    "assets",
    "mechanisms",
    "hands",
    "transfer",
    "assets",
    "interaction",
    "shared",
    "fr3",
    "assets",
    "rest",
    "team",
    "sparse",
    "assets",
    "hands",
    "solo",
    "contact",
    "assets",
    "mechanisms",
    "fr3",
    "interaction",
)


def _manipulation_schedule(manifest):
    """Cycle over families first so numerous exports of one robot cannot dominate."""
    groups = manifest.get("manipulation_groups", {})
    slots = _SHARED_SLOTS if "dt_per_layout" in manifest else _MANIPULATION_SLOTS
    if set(groups) != set(slots) or manifest.get("grid_layouts"):
        raise ValueError("Expected the manipulation bank without linked grids")
    names = []
    for families in groups.values():
        if not families or any(not family for family in families):
            raise ValueError("Every manipulation group and family must contain layouts")
        for family in families:
            names.extend(family)
    if sorted(names) != sorted(manifest["files"]) or any(name.startswith("grid_") for name in names):
        raise ValueError("Every manipulation layout must occur exactly once without linked grids")
    return groups


class AssetPool:
    """Select different Newton models per worker and keep the hammer task on its own schedule."""

    def __init__(
        self, directory, worlds, network, seed, device, rank, workers, *, interaction_mix=False, manipulation_mix=False
    ):
        self.directory = directory
        self.manifest = json.loads((directory / "manifest.json").read_text())
        self.keys = sorted(self.manifest["files"])
        self.newton = [key for key in self.keys if key != "hammer"]
        if not self.newton or "hammer" not in self.keys or self.manifest["length"] != len(A8_BUDGETS):
            raise ValueError("The training bank must include Newton, HammerInsertion and full windows")
        if manipulation_mix and interaction_mix:
            raise ValueError("Choose only one asset schedule")
        self.manipulation = _manipulation_schedule(self.manifest) if manipulation_mix else None
        self.interactions = []
        if interaction_mix:
            self.interactions = sorted(set(self.manifest.get("interaction_layouts", [])))
            if not self.interactions or not set(self.interactions) < set(self.newton):
                raise ValueError("The manifest must name a nonempty subset of Newton layouts for interactions")
            self.newton = sorted(set(self.newton) - set(self.interactions))
        self.grids = sorted(self.manifest.get("grid_layouts", [])) if interaction_mix else []
        if self.grids and not set(self.grids) < set(self.interactions):
            raise ValueError("Linked layouts must be a subset of interactions")
        self.other_interactions = sorted(set(self.interactions) - set(self.grids))
        self.worlds = worlds
        self.network = network
        self.device = device
        self.rank, self.workers = rank, workers
        self.rng = np.random.default_rng(seed)
        self.schedule_generator = torch.Generator(device=wp.device_to_torch(device)).manual_seed(seed + 100000)
        self.problems = {}
        self.hist = torch.zeros(
            (len(self.keys), max(A8_BUDGETS) + 1), dtype=torch.long, device=wp.device_to_torch(device)
        )
        self.visits = torch.zeros(len(self.keys), dtype=torch.long, device=self.hist.device)
        self.window = None

    def select_scene(self, index, live):
        """Keep live collision checks collective, and stagger recorded sources across ranks."""
        if self.manipulation:
            slots = _SHARED_SLOTS if "dt_per_layout" in self.manifest else _MANIPULATION_SLOTS
            cycle, offset = divmod(index, len(slots))
            slot = (offset + self.rank) % len(slots)
            group = slots[slot]
            families = self.manipulation[group]
            ordinal = cycle * slots.count(group) + slots[:slot].count(group)
            turn, family = divmod(ordinal + self.rank, len(families))
            names = families[family]
            return self._use(names[(turn + self.rank) % len(names)])
        period = 10 if self.interactions else 4
        cycle, offset = divmod(index, period)
        if offset == 0:
            return live[cycle % len(live)]
        if not self.interactions:
            return self.select(index)
        # One live window and nine recorded windows. Each worker visits all nine slots once.
        slot = (offset - 1 - self.rank) % 9
        group, within = divmod(slot, 3)
        if within < 2:
            layouts = self.interactions
            ordinal = cycle * 6 + group * 2 + within
            # Reserve two of six interaction slots for the linked-robot training sizes.
            if self.grids:
                if group == 0:
                    layouts = self.grids
                    ordinal = cycle * 2 + within
                else:
                    layouts = self.other_interactions
                    ordinal = cycle * 4 + 2 * (group - 1) + within
        elif group < 2:
            layouts = self.newton
            ordinal = cycle * 2 + group
        else:
            return self._use("hammer")
        start = (len(layouts) * self.rank) // self.workers
        return self._use(layouts[(ordinal + start) % len(layouts)])

    def select(self, index):
        # Offset each rank around the catalog. Each rank visits every layout.
        if index % 4 == 1:
            self.name = "hammer"
        else:
            cycle = 2 * (index // 4) + int(index % 4 == 3)
            self.name = self.newton[(cycle + (len(self.newton) * self.rank) // self.workers) % len(self.newton)]
        return self._use(self.name)

    def _use(self, name):
        self.name = name
        self.samples = self.hist[self.keys.index(name)]
        return self

    def collect(self, dt):
        if "dt_per_layout" not in self.manifest and abs(dt - self.manifest["timestep"]) > 1e-9:
            raise ValueError("Recorded timestep differs from the policy rollout")
        name = self.name
        path = self.directory / (name + ".npz")
        if name not in self.problems and hashlib.sha256(path.read_bytes()).hexdigest() != self.manifest["files"][name]:
            raise ValueError(f"Unexpected training data for {name}")
        with np.load(path, allow_pickle=False) as arrays:
            if name not in self.problems:
                with torch.random.fork_rng(devices=[self.device.ordinal]):
                    self.problems[name] = RecordedProblem(
                        str(arrays["xml"]), int(arrays["nefc"].max()), self.worlds, self.network, self.device
                    )
            expected = self.manifest.get("dt_per_layout", {}).get(name, dt)
            if abs(self.problems[name].mj_model.opt.timestep - expected) > 1e-9:
                raise ValueError(f"Unexpected timestep for {name}")
            episodes = len(arrays["counts"])
            ids = self.rng.choice(episodes, self.worlds, replace=False)
            self.window = RecordedWindow(self.problems[name], arrays, ids)
            self.visits[self.keys.index(name)] += 1

    def statistics(self):
        totals = torch.cat((self.visits[:, None], self.hist), dim=1)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(totals)
        return {
            key: {"windows": row[0], "active_samples_by_iteration": row[1:]}
            for key, row in zip(self.keys, totals.tolist(), strict=True)
        }
