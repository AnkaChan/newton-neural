"""Advance prescribed body motion alongside the cloth optimizer."""

from dataclasses import dataclass, replace
import math
from types import SimpleNamespace

import torch

from ..geometry.collision import Detector
from ..geometry.topology import contact_filter_keys, mesh_topology
from ..sim.contacts import CollisionInfo
from ..sim.control import Control
from ..sim.state import CollisionSnapshot, History
from .animated_contact import target_pressure
from .dat import DAT, truncated_log_scale


@dataclass(frozen=True)
class BodyMotionConfig:
    dat: bool = True
    stages: int = 5
    iterations_per_stage: int = 2
    settle_iterations: int = 10
    max_stage_displacement: float | None = None
    contact_refresh: str = "stage"
    refresh_interval: int | None = 1
    self_contact: bool = False
    contact_target: bool = False
    coherent_motion: bool = False
    pair_contact_stiffness: float = 0.0
    pair_contact_radius: float | None = None
    pair_friction: bool = True
    pair_contact_target: bool = False

    def __post_init__(self):
        for name in ("stages", "iterations_per_stage"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.refresh_interval is not None and (
                type(self.refresh_interval) is not int or self.refresh_interval < 1):
            raise ValueError("refresh_interval must be a positive integer or null")
        if type(self.settle_iterations) is not int or self.settle_iterations < 0:
            raise ValueError("settle_iterations must be a nonnegative integer")
        if self.max_stage_displacement is not None and (
                not math.isfinite(self.max_stage_displacement) or self.max_stage_displacement <= 0):
            raise ValueError("max_stage_displacement must be finite and positive")
        if (not math.isfinite(self.pair_contact_stiffness) or self.pair_contact_stiffness < 0
                or (self.pair_contact_stiffness and not self.dat)):
            raise ValueError("pair contact requires body DAT and nonnegative stiffness")
        if self.pair_contact_radius is not None and (
                not math.isfinite(self.pair_contact_radius) or self.pair_contact_radius <= 0):
            raise ValueError("pair_contact_radius must be finite and positive")
        if self.contact_refresh not in {"stage", "frame"} or (self.dat and self.contact_refresh == "frame"):
            raise ValueError("frame contact reuse requires prescribed, untruncated body motion")


class BodyDAT:
    """One candidate pool for cloth/cloth, cloth/body, and optional body/body."""

    def __init__(self, cloth, body, body_faces, solver_config, motion_config):
        if cloth.config.undirected_edge_contacts:
            raise NotImplementedError("undirected_edge_contacts is not supported with joint cloth and body DAT")
        radius = motion_config.pair_contact_radius or cloth.config.body_contact_radius
        if motion_config.pair_contact_stiffness and radius > solver_config.collision_query_radius:
            raise ValueError("joint collision queries must cover the extra contact radius")
        self.nv, self.nf, self.ne = len(cloth.rest), len(cloth.faces), len(cloth.edges)
        self.body_surface = torch.zeros(len(body), dtype=torch.bool, device=body.device)
        self.body_surface[body_faces.flatten()] = True
        self.has_unused_vertices = not bool(self.body_surface.all())
        self.surface_vertices = torch.cat((torch.ones(self.nv, dtype=torch.bool, device=body.device),
                                           self.body_surface))
        body_edges, _, _ = mesh_topology(body_faces)
        faces = torch.cat((cloth.faces, body_faces + self.nv))
        edges = torch.cat((cloth.edges, body_edges + self.nv))
        body_vt, body_ee = contact_filter_keys(
            body_faces, body_edges, len(body), cloth.config.topological_filter_rings)
        vt = torch.cat((
            (cloth.vertex_triangle_filter // self.nf) * len(faces) + cloth.vertex_triangle_filter % self.nf,
            (body_vt // len(body_faces) + self.nv) * len(faces) + body_vt % len(body_faces) + self.nf,
        )).sort().values
        ee = torch.cat((
            (cloth.edge_edge_filter // self.ne) * len(edges) + cloth.edge_edge_filter % self.ne,
            (body_ee // len(body_edges) + self.ne) * len(edges) + body_ee % len(body_edges) + self.ne,
        )).sort().values
        self.model = SimpleNamespace(
            rest=torch.cat((cloth.rest, body)), faces=faces, edges=edges,
            vertex_triangle_filter=vt, edge_edge_filter=ee,
            config=replace(cloth.config, vertex_contact_buffer_size=None, edge_contact_buffer_size=None),
        )
        self.detector = Detector(self.model, broad_phase=solver_config.collision_broad_phase)
        self.dat = DAT(self.model, query_radius=solver_config.collision_query_radius,
                       gamma=solver_config.dat_gamma, mode="incremental")
        self.config = motion_config
        self.snapshot = None
        self.cloth_snapshot = None
        self.updates = 0
        self.detections = 0

    @torch.no_grad()
    def detect(self, positions):
        reference = positions.clone()
        pairs = self.detector.detect(reference, self.dat.query_radius)
        vt = self.surface_vertices[pairs.vertex_ids]
        if not self.config.self_contact:
            vt &= (pairs.vertex_ids < self.nv) | (pairs.face_ids < self.nf)
            ee = (pairs.first_edge_ids < self.ne) | (pairs.second_edge_ids < self.ne)
        else:
            ee = torch.ones_like(pairs.first_edge_ids, dtype=torch.bool)
        pairs = CollisionInfo(pairs.vertex_ids[vt], pairs.face_ids[vt],
                              pairs.first_edge_ids[ee], pairs.second_edge_ids[ee])
        self.snapshot = CollisionSnapshot(reference, pairs)
        vt = (pairs.vertex_ids < self.nv) & (pairs.face_ids < self.nf)
        ee = (pairs.first_edge_ids < self.ne) & (pairs.second_edge_ids < self.ne)
        self.cloth_snapshot = CollisionSnapshot(reference[:self.nv], CollisionInfo(
            pairs.vertex_ids[vt], pairs.face_ids[vt],
            pairs.first_edge_ids[ee], pairs.second_edge_ids[ee]))
        # Cloth vertices already receive nearest-body surface forces.
        vt = (pairs.vertex_ids >= self.nv) & (pairs.face_ids < self.nf)
        ee = (pairs.first_edge_ids < self.ne) & (pairs.second_edge_ids >= self.ne)
        self.cross_pairs = CollisionInfo(pairs.vertex_ids[vt], pairs.face_ids[vt],
                                        pairs.first_edge_ids[ee], pairs.second_edge_ids[ee])
        self.updates = 0
        self.detections += 1

    @torch.no_grad()
    def project(self, cloth, body, cloth_proposal, body_proposal):
        current = torch.cat((cloth, body))
        if self.snapshot is None or (self.config.refresh_interval is not None
                                      and self.updates >= self.config.refresh_interval):
            self.detect(current)
        result = self.dat.project(self.snapshot, torch.cat((cloth_proposal, body_proposal)), current)
        positions = result.positions
        if self.config.coherent_motion:
            delta = body_proposal - body
            length_squared = delta.square().sum(-1)
            fraction = ((positions[self.nv:] - body) * delta).sum(-1) / length_squared.clamp_min(1e-30)
            fraction = torch.where((length_squared > 1e-20) & self.body_surface, fraction, 1.).amin().clamp(0, 1)
            positions = torch.cat((positions[:self.nv], body + fraction * delta))
        if self.has_unused_vertices:
            positions[self.nv:] = torch.where(self.body_surface[:, None], positions[self.nv:], body_proposal)
        self.updates += 1
        if bool(result.needs_refresh[0]):
            self.detect(positions)
        return positions[:self.nv], positions[self.nv:]


class AnimatedBody:
    """Inference state for one body trajectory; truncated motion carries between frames."""

    def __init__(self, solver, body, body_faces, config, targets=None):
        if solver.has_pins:
            raise ValueError("staged body motion currently requires cloth without hard pins")
        if solver.config.body_window() > 1:
            raise ValueError("body_interpolation_window is for scenes without a body_motion block")
        if config.dat and solver.config.collision_detection == "iterations":
            raise ValueError("use body_motion.refresh_interval for joint collision detection")
        self.solver, self.config = solver, config
        self.positions = body.clone()
        self.targets = targets
        self.joint = BodyDAT(solver.model, body, body_faces, solver.config, config) if config.dat else None
        self.metrics = {}

    def _contact(self, state, frame_body, target=None):
        surface = target if self.config.contact_target and target is not None else self.positions
        state.body_contact = self.solver.body_query.query(state.candidate, surface, frame_body)
        if self.targets is not None:
            self.solver.energy.targets = self.targets(self.positions)

    @torch.no_grad()
    def step(self, state, control):
        solver, config = self.solver, self.config
        frame_body = self.positions.clone()
        maximum = float((control.body_next - frame_body).norm(dim=-1).max())
        stages = (max(1, math.ceil(maximum / config.max_stage_displacement))
                  if config.max_stage_displacement is not None else config.stages)
        iterations = stages * config.iterations_per_stage + config.settle_iterations
        active_control = Control(frame_body, frame_body, control.pin_targets, control.external_forces)
        detections = self.joint.detections if self.joint else 0
        if self.joint is None:
            initial_control = (control if config.contact_refresh == "frame" else active_control)
            solver.prepare(state, initial_control)
            frame_contact = state.body_contact
        else:
            state.inertial = state.positions + solver.model.config.timestep * state.velocity
            state.candidate, self.positions = self.joint.project(
                state.positions, self.positions, state.inertial, self.positions)
            state.collision_snapshot = self.joint.cloth_snapshot
            state.iteration = 0
            if state.history is None:
                state.history = solver.network.initial_history(state.positions[None], solver.mean_edge_length)
        previous_stage = 0
        for iteration in range(iterations):
            stage = min(iteration // config.iterations_per_stage + 1, stages)
            target = torch.lerp(frame_body, control.body_next, stage / stages)
            if self.joint is None:
                self.positions = target
            if self.joint is None and config.contact_refresh == "frame" and stage != previous_stage:
                fraction = stage / stages
                # Barycentric surface motion is linear within a physical step.
                state.body_contact = replace(frame_contact,
                    points=frame_contact.points - (1 - fraction) * frame_contact.displacement,
                    displacement=fraction * frame_contact.displacement,
                    collision_points=frame_contact.collision_points - (1 - fraction) * frame_contact.collision_displacement,
                    collision_displacement=fraction * frame_contact.collision_displacement)
                if self.targets is not None:
                    solver.energy.targets = self.targets(self.positions)
            elif self.joint is not None or (config.contact_refresh == "stage" and stage != previous_stage):
                self._contact(state, frame_body, target)
            previous_stage = stage
            # A new contact surface changes the objective, so recompute its gradient.
            gradient = None
            if config.pair_contact_stiffness:
                gradient = solver.energy.gradient(state.candidate, state.inertial, state.positions,
                    state.body_contact, cloth_pairs=state.collision_snapshot.contacts)
                _, pressure = target_pressure(self.joint, state.candidate, self.positions,
                    target if config.pair_contact_target else self.positions,
                    config.pair_contact_stiffness, previous=torch.cat((state.positions, frame_body)),
                    radius=config.pair_contact_radius,
                    friction=solver.model.material.friction_coefficient if config.pair_friction else 0.)
                gradient += pressure
            inputs = solver.network_inputs(state, active_control, gradient=gradient)
            update, history = solver.network_update(inputs)
            before = state.candidate
            proposal = before + update[0]
            if self.joint is None:
                proposal = solver._truncate(state, proposal)
            else:
                proposal, self.positions = self.joint.project(before, self.positions, proposal, target)
                state.collision_snapshot = self.joint.cloth_snapshot
            state.candidate = proposal
            log_scale = history.log_scale
            if solver.config.truncated_scale:
                if self.joint is not None:
                    raise NotImplementedError("truncated_scale is not supported with joint cloth and body DAT")
                log_scale = truncated_log_scale(log_scale[0], solver.truncation_scales)[None]
            state.history = History(history.last_gradient, (proposal - before)[None], log_scale, history.older)
            state.iteration += 1
        if self.joint is not None:
            self._contact(state, frame_body)
        _, terms = solver.energy.evaluate(state.candidate, state.inertial, state.positions,
                                           state.body_contact, cloth_pairs=state.collision_snapshot.contacts)
        if config.pair_contact_stiffness:
            terms["animated_contact"], _ = target_pressure(
                self.joint, state.candidate, self.positions,
                control.body_next if config.pair_contact_target else self.positions,
                config.pair_contact_stiffness, previous=torch.cat((state.positions, frame_body)),
                radius=config.pair_contact_radius,
                friction=solver.model.material.friction_coefficient if config.pair_friction else 0.)
        if control.external_forces is not None:
            terms["external"] = -(control.external_forces * state.candidate).sum()
        error = (self.positions - control.body_next).norm(dim=-1)
        self.metrics = dict(
            body_stages=stages, iterations=iterations, body_motion_max_mm=maximum * 1000,
            body_target_rms_mm=float(error.square().mean().sqrt() * 1000),
            body_target_p99_mm=float(torch.quantile(error, .99) * 1000),
            body_target_max_mm=float(error.max() * 1000),
            joint_detections=self.joint.detections - detections if self.joint else 0,
        )
        solver.finish(state)
        return dict(zip(terms, torch.stack(tuple(terms.values())).tolist()))
