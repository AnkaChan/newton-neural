"""Rigid-deformable DAT for the evaluation rollouts (``rollout_v2.py --rigid-deformable-dat``).

DAT (Divide and Truncate) cuts each update so that no vertex passes through a triangle and no edge
passes through an edge. The training loop has it only for pairs of the deformable surface (self-contact
DAT, ``solver.dat``). This module adds the pairs between the deformable surface and the kinematic rigid
parts (grippers, colliders, ground), as ``BodyDAT`` does for one trajectory at inference.

The rigid parts move with the deformable vertices in one projection. The target of a part is its
prescribed pose at the end of the step. When DAT cuts the move of a part, the part keeps its shape and
waits: the rest of the move carries over to the next iterations and the next steps.
"""

import torch

from leco._src.geometry.body_contact import _components
from leco._src.sim.contacts import CollisionInfo
from leco._src.sim.state import CollisionSnapshot
from leco._src.solver.animated_body import BodyDAT, BodyMotionConfig
from leco._src.training.batch import TrainingBatch


class RigidDAT(BodyDAT):
    """One candidate pool for the deformable surface and the rigid parts of one episode.

    ``self_contact``: True also truncates the pairs inside the deformable surface. False truncates only
    the pairs between a deformable primitive and a rigid primitive. The isotropic bound (no vertex moves
    farther than ``gamma * query_radius / 2`` from the last detection) applies in both cases.
    """

    def __init__(self, model, body, body_faces, solver_config, *, self_contact):
        super().__init__(model, body, body_faces, solver_config, BodyMotionConfig(dat=True, refresh_interval=None))
        # With tets only the boundary vertices are contact queries, as SurfaceDetector.
        surface = torch.zeros(self.nv, dtype=torch.bool, device=body.device)
        surface[model.faces.unique()] = True
        self.surface_vertices = torch.cat((surface, self.body_surface))
        self.self_contact = self_contact
        # The rigid part of each body vertex; vertices outside every triangle share one extra part.
        parts = _components(body_faces)
        self.part = torch.full((len(body),), len(parts), dtype=torch.long, device=body.device)
        for index, faces in enumerate(parts):
            self.part[faces.flatten()] = index
        self.parts = len(parts) + 1

    @torch.no_grad()
    def detect(self, positions):
        reference = positions.clone()
        pairs = self.detector.detect(reference, self.dat.query_radius)
        v, f, a, b = pairs.vertex_ids, pairs.face_ids, pairs.first_edge_ids, pairs.second_edge_ids
        keep = self.surface_vertices[v] & ((v < self.nv) | (f < self.nf))           # no pair inside the rigid parts
        v, f = v[keep], f[keep]
        keep = (a < self.ne) | (b < self.ne)
        a, b = a[keep], b[keep]
        inner_vt, inner_ee = (v < self.nv) & (f < self.nf), (a < self.ne) & (b < self.ne)
        # The self-contact pairs of the energy, with or without their truncation.
        self.cloth_snapshot = CollisionSnapshot(reference[:self.nv], CollisionInfo(
            v[inner_vt], f[inner_vt], a[inner_ee], b[inner_ee]))
        if not self.self_contact:
            v, f, a, b = v[~inner_vt], f[~inner_vt], a[~inner_ee], b[~inner_ee]
        self.pair_count = len(v) + len(a)
        self.snapshot = CollisionSnapshot(reference, CollisionInfo(
            v.contiguous(), f.contiguous(), a.contiguous(), b.contiguous()))
        self.updates = 0
        self.detections += 1

    @torch.no_grad()
    def project(self, cloth, body, cloth_proposal, body_proposal):
        current = torch.cat((cloth, body))
        if self.snapshot is None:
            self.detect(current)
        result = self.dat.project(self.snapshot, torch.cat((cloth_proposal, body_proposal)), current)
        positions = result.positions
        # A rigid part keeps its shape: every vertex takes the smallest share of the move in its part.
        delta = body_proposal - body
        length = delta.square().sum(-1)
        share = ((positions[self.nv:] - body) * delta).sum(-1) / length.clamp_min(1e-30)
        share = torch.where((length > 1e-20) & self.body_surface, share, 1.).clamp(0, 1)
        share = torch.ones(self.parts, device=body.device, dtype=share.dtype).scatter_reduce(
            0, self.part, share, "amin")
        positions = torch.cat((positions[:self.nv], body + share[self.part, None] * delta))
        self.updates += 1
        if bool(result.needs_refresh[0]):
            self.detect(positions)
        return positions[:self.nv].contiguous(), positions[self.nv:].contiguous()


def attach(episode, *, self_contact):
    """Give a unit-test episode its joint DAT. Garment-on-body episodes keep the plain loop."""
    episode.rigid_dat = None
    if episode.sequence.source != "unit_test" or episode.solver.body_query is None:
        return
    solver, control = episode.solver, episode.control
    episode.rigid_dat = RigidDAT(solver.model, control.body_current, solver.body_query.faces, solver.config,
                                 self_contact=self_contact)
    solver.dat = None                                                      # the joint DAT also holds the self-contact pairs
    episode.body = control.body_current.clone()                           # where the rigid parts really are
    episode.frame_body = episode.body
    episode.prepared_frame = -1


@torch.no_grad()
def prepare(episodes):
    """Start the physical step of the episodes that the pool has just prepared."""
    for episode in episodes:
        joint, state = getattr(episode, "rigid_dat", None), episode.state
        if joint is None or state.iteration != 0 or episode.prepared_frame == state.frame:
            continue
        episode.frame_body = episode.body
        joint.snapshot = None                                              # one detection at the start of each step
        state.candidate, episode.body = joint.project(
            state.positions, episode.body, state.inertial, episode.control.body_next)
        _contact(episode, state.candidate)
        episode.prepared_frame = state.frame


def _contact(episode, positions):
    state = episode.state
    state.collision_snapshot = episode.rigid_dat.cloth_snapshot
    state.body_contact = episode.solver.body_query.query(positions, episode.body, episode.frame_body)


class RigidDATBatch(TrainingBatch):
    """The training batch loop with the joint DAT for the episodes that have one."""

    def project(self, group, proposal, candidate, sizes, finite_proposal):
        joints = [getattr(e, "rigid_dat", None) for e in group]
        if not any(joint is not None for joint in joints):
            return super().project(group, proposal, candidate, sizes, finite_proposal)
        projected = []
        rows = zip(group, joints, proposal.split(sizes), candidate.split(sizes))
        for row, (e, joint, x, old) in enumerate(rows):
            if joint is None:
                x, _ = super().project([e], x, old, [len(x)], finite_proposal[row:row + 1])
            else:
                x = torch.where(finite_proposal[row], x, old)
                x, e.body = joint.project(old, e.body, x, e.control.body_next)
                _contact(e, x)
            projected.append(x)
        return torch.cat(projected), True                                  # the contact of the joint episodes changed

    def iterate(self, episodes, selected, **stiffness):
        """As TrainingBatch.iterate. When an episode fails, the others repeat the iteration without it:
        the single-episode path of the base class has no joint DAT."""
        saved = {}
        for index in selected:
            e = episodes[index]
            joint = getattr(e, "rigid_dat", None)
            if joint is not None:
                saved[index] = (e.body, e.state.body_contact, e.state.collision_snapshot,
                                joint.snapshot, joint.cloth_snapshot, joint.updates)
        completed = super().iterate(episodes, selected, **stiffness)
        if len(completed) == len(selected) or not saved:
            return completed
        for index, (body, contact, snapshot, joint_snapshot, cloth_snapshot, updates) in saved.items():
            e = episodes[index]
            e.body, e.state.body_contact, e.state.collision_snapshot = body, contact, snapshot
            e.rigid_dat.snapshot, e.rigid_dat.cloth_snapshot, e.rigid_dat.updates = joint_snapshot, cloth_snapshot, updates
        return self.iterate(episodes, [index for index, _ in completed], **stiffness)
