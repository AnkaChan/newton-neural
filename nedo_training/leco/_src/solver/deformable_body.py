"""Optimize an animated membrane and cloth, then truncate their motion together."""

from dataclasses import dataclass, replace
import math

import torch
import warp as wp

from ..geometry.body_contact import _triangle_projection
from ..geometry.collision_kernels import _from_torch, _warp_stream
from ..sim.builder import ModelBuilder
from ..sim.model import Material
from ..sim.state import History, State
from .animated_body import BodyDAT, BodyMotionConfig
from .contact import contact_potential
from .friction import friction_work
from .elasticity import normal_derivative
from .solver_learned import SolverLearned

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.func
def hinge_angle(x: wp.array[wp.vec3], h: wp.vec4i):
    a, b = x[h[2]] - x[h[0]], x[h[3]] - x[h[0]]
    c, d = x[h[3]] - x[h[1]], x[h[2]] - x[h[1]]
    n1, n2 = wp.normalize(wp.cross(a, b)), wp.normalize(wp.cross(c, d))
    tangent = wp.normalize(x[h[3]] - x[h[2]])
    return wp.atan2(wp.dot(tangent, wp.cross(n1, n2)), wp.dot(n1, n2))


@wp.func
def hinge_derivatives(x: wp.array[wp.vec3], h: wp.vec4i):
    a, b = x[h[2]] - x[h[0]], x[h[3]] - x[h[0]]
    c, d = x[h[3]] - x[h[1]], x[h[2]] - x[h[1]]
    first, second, edge = wp.cross(a, b), wp.cross(c, d), x[h[3]] - x[h[2]]
    first_length, second_length, edge_length = wp.length(first), wp.length(second), wp.length(edge)
    valid = first_length > 1.e-12 and second_length > 1.e-12 and edge_length > 1.e-12
    angle, gi, gj, gk, gl = float(0.0), wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0)
    if valid:
        n1, n2, tangent = first / first_length, second / second_length, edge / edge_length
        cross = wp.cross(n1, n2)
        cosine, sine = wp.dot(n1, n2), wp.dot(tangent, cross)
        angle = wp.atan2(sine, cosine)
        dc, ds = -sine / (cosine * cosine + sine * sine), cosine / (cosine * cosine + sine * sine)
        g1 = normal_derivative(n1, first_length, dc * n2 + ds * wp.cross(n2, tangent))
        g2 = normal_derivative(n2, second_length, dc * n1 + ds * wp.cross(tangent, n1))
        ge = normal_derivative(tangent, edge_length, ds * cross)
        ga, gb, gc, gd = wp.cross(b, g1), wp.cross(g1, a), wp.cross(d, g2), wp.cross(g2, c)
        gi, gj, gk, gl = -ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge
    return angle, gi, gj, gk, gl, valid


@wp.kernel
def update_body_rest(
    target: wp.array[wp.vec3], faces: wp.array2d[wp.int64], hinges: wp.array2d[wp.int64],
    dm: wp.array3d[float], area: wp.array[float], angles: wp.array[float], weights: wp.array[float], edge_ke: float,
):
    i = wp.tid()
    if i < faces.shape[0]:
        a, b = target[faces[i, 1]] - target[faces[i, 0]], target[faces[i, 2]] - target[faces[i, 0]]
        length, cross = wp.length(a), wp.length(wp.cross(a, b))
        projection = wp.dot(a, b) / length
        height = cross / length
        dm[i, 0, 0] = 1.0 / length
        dm[i, 0, 1] = -projection / (length * height)
        dm[i, 1, 0] = 0.0
        dm[i, 1, 1] = 1.0 / height
        area[i] = .5 * cross
    if i < hinges.shape[0]:
        h = wp.vec4i(int(hinges[i, 0]), int(hinges[i, 1]), int(hinges[i, 2]), int(hinges[i, 3]))
        angles[i] = hinge_angle(target, h)
        weights[i] = edge_ke * wp.length(target[h[3]] - target[h[2]])


@wp.kernel
def body_tethers_and_bending(
    x: wp.array[wp.vec3], target: wp.array[wp.vec3], stiffness: float,
    hinges: wp.array2d[wp.int64], angles: wp.array[float], weights: wp.array[float],
    values: wp.array2d[float], gradient: wp.array[wp.vec3],
):
    h = wp.tid()
    if h < x.shape[0]:
        gap = x[h] - target[h]
        values[0, h] = .5 * stiffness * wp.length_sq(gap)
        wp.atomic_add(gradient, h, stiffness * gap)
    if h < hinges.shape[0]:
        i, j, k, l = hinges[h, 0], hinges[h, 1], hinges[h, 2], hinges[h, 3]
        angle, gi, gj, gk, gl, valid = hinge_derivatives(x, wp.vec4i(int(i), int(j), int(k), int(l)))
        if valid:
            delta = angle - angles[h]
            delta = wp.atan2(wp.sin(delta), wp.cos(delta))
            values[1, h] = .5 * weights[h] * delta * delta
            scale = weights[h] * delta
            wp.atomic_add(gradient, i, scale * gi)
            wp.atomic_add(gradient, j, scale * gj)
            wp.atomic_add(gradient, k, scale * gk)
            wp.atomic_add(gradient, l, scale * gl)


@wp.kernel
def body_displacement_springs(
    x: wp.array[wp.vec3], target: wp.array[wp.vec3], edges: wp.array2d[wp.int64],
    stiffness: float, values: wp.array2d[float], gradient: wp.array[wp.vec3],
):
    edge = wp.tid()
    i, j = edges[edge, 0], edges[edge, 1]
    difference = (x[j] - target[j]) - (x[i] - target[i])
    values[2, edge] = .5 * stiffness * wp.length_sq(difference)
    wp.atomic_add(gradient, i, -stiffness * difference)
    wp.atomic_add(gradient, j, stiffness * difference)


@wp.kernel
def joint_contact(
    x: wp.array[wp.vec3], previous: wp.array[wp.vec3],
    faces: wp.array2d[wp.int64], edges: wp.array2d[wp.int64],
    vertices: wp.array[wp.int64], face_ids: wp.array[wp.int64],
    first_edges: wp.array[wp.int64], second_edges: wp.array[wp.int64],
    cloth_vertices: int, cloth_radius: float, body_radius: float,
    cloth_stiffness: float, body_stiffness: float, cloth_friction: float, body_friction: float,
    self_radius: float, self_stiffness: float,
    smoothing: float, edge_epsilon: float, values: wp.array2d[float], gradient: wp.array[wp.vec3],
):
    pair = wp.tid()
    ids, weights = wp.vec4i(0), wp.vec4(0.0)
    separation = wp.vec3d(0.0)
    if pair < vertices.shape[0]:
        face = face_ids[pair]
        ids = wp.vec4i(int(vertices[pair]), int(faces[face, 0]), int(faces[face, 1]), int(faces[face, 2]))
        relative, bary, _normal = _triangle_projection(
            wp.vec3d(x[ids[0]]), wp.vec3d(x[ids[1]]), wp.vec3d(x[ids[2]]), wp.vec3d(x[ids[3]]))
        weights = wp.vec4(1.0, -float(bary[0]), -float(bary[1]), -float(bary[2]))
        separation = relative
    else:
        row = pair - vertices.shape[0]
        first, second = first_edges[row], second_edges[row]
        # The detector stores both directions; this kernel differentiates all four vertices.
        if first >= second:
            return
        ids = wp.vec4i(int(edges[first, 0]), int(edges[first, 1]), int(edges[second, 0]), int(edges[second, 1]))
        parameters = wp.closest_point_edge_edge(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], edge_epsilon)
        s, t = parameters[0], parameters[1]
        weights = wp.vec4(1.0 - s, s, t - 1.0, -t)
        separation = (wp.vec3d(x[ids[0]]) - wp.vec3d(x[ids[2]])
                      + wp.float64(s) * (wp.vec3d(x[ids[1]]) - wp.vec3d(x[ids[0]]))
                      - wp.float64(t) * (wp.vec3d(x[ids[3]]) - wp.vec3d(x[ids[2]])))
    is_cloth = wp.max(ids) < cloth_vertices
    radius, stiffness, friction = body_radius, body_stiffness, body_friction
    if is_cloth:
        radius, stiffness, friction = cloth_radius, cloth_stiffness, cloth_friction
    elif wp.min(ids) >= cloth_vertices:
        radius, stiffness, friction = self_radius, self_stiffness, 0.0
    distance = float(wp.length(separation))
    if distance >= radius or distance <= 1.e-12:
        return
    normal = wp.vec3(separation / wp.float64(distance))
    value, load = contact_potential(distance, radius, stiffness, 1.e-5, True)
    slip = wp.vec3(0.0)
    for corner in range(4):
        slip += weights[corner] * (x[ids[corner]] - previous[ids[corner]])
    work, friction_gradient = friction_work(slip, normal, friction * load, smoothing)
    values[0, pair] = value
    values[1, pair] = work
    for corner in range(4):
        wp.atomic_add(gradient, ids[corner], weights[corner] * (friction_gradient - load * normal))


@wp.kernel
def attachment_reaction(
    cloth: wp.array[wp.vec3], body: wp.array[wp.vec3], targets: wp.array[wp.vec3],
    cloth_ids: wp.array[wp.int64], body_ids: wp.array2d[wp.int64],
    barycentric: wp.array[wp.vec3], offsets: wp.array[wp.vec3], stiffness: float,
    gradient: wp.array[wp.vec3],
):
    row = wp.tid()
    i, j, k = body_ids[row, 0], body_ids[row, 1], body_ids[row, 2]
    a, b = body[j] - body[i], body[k] - body[i]
    u = wp.normalize(a)
    axis = wp.cross(u, b)
    n = wp.normalize(axis)
    target_gradient = -stiffness * (cloth[cloth_ids[row]] - targets[row])
    offset = offsets[row]
    gu = offset[0] * target_gradient + wp.cross(offset[1] * target_gradient, n)
    gn = offset[2] * target_gradient + wp.cross(u, offset[1] * target_gradient)
    gs = normal_derivative(n, wp.length(axis), gn)
    gu += wp.cross(b, gs)
    gb = wp.cross(gs, u)
    ga = normal_derivative(u, wp.length(a), gu)
    bary = barycentric[row]
    first = wp.int64(cloth.shape[0])
    wp.atomic_add(gradient, first+i, bary[0] * target_gradient - ga - gb)
    wp.atomic_add(gradient, first+j, bary[1] * target_gradient + ga)
    wp.atomic_add(gradient, first+k, bary[2] * target_gradient + gb)


@dataclass(frozen=True)
class DeformableBodyConfig:
    density: float = .2
    tri_ke: float = 30.
    tri_ka: float = 40.
    edge_ke: float = .001
    spring_stiffness: float = 1000.
    velocity_damping: float = 30.
    stages: int = 10
    iterations_per_stage: int = 2
    settle_iterations: int = 20
    max_stage_displacement: float | None = None
    refresh_interval: int | None = None
    self_contact: bool = True
    self_contact_radius: float = .001
    self_contact_stiffness: float = 1000.
    initial_relaxation_steps: int = 0
    neighbor_stiffness: float = 0.
    target_origin: str = "simulation"


class DeformableBody:
    """The animation supplies spring targets, not prescribed collision vertices."""

    def __init__(self, solver, body, body_faces, config, targets=None, attachments=None):
        if solver.has_pins:
            raise ValueError("deformable body requires cloth without hard pins")
        if config.target_origin not in ("simulation", "animation"):
            raise ValueError("target_origin must be simulation or animation")
        self.solver, self.config, self.targets = solver, config, targets
        self.attachments = attachments
        self.positions = body.clone()
        self.ids = body_faces.flatten().unique(sorted=True)
        remap = body_faces.new_full((len(body),), -1)
        remap[self.ids] = torch.arange(len(self.ids), device=body.device)
        physics = replace(solver.model.config, gravity=0., body_contact_stiffness=0., cloth_contact_stiffness=0.)
        material = Material(config.density, config.tri_ke, config.tri_ka, config.edge_ke, 0.)
        model = ModelBuilder(body[self.ids], remap[body_faces]).build(material, physics)
        # The body uses animated rest curvature instead of the cloth's flat rest curvature.
        model.bending_weight.zero_()
        self.body_solver = SolverLearned(model, solver.network, body_faces[:0], config=replace(
            solver.config, dat=False, collision_detection="pre_init", reuse_collision_snapshot=False))
        self.body_state = State(body[self.ids].clone(), torch.zeros_like(body[self.ids]))
        self.angles = model.bending_weight.clone()
        self.weights = model.bending_weight.clone()
        self.joint = BodyDAT(solver.model, body, body_faces, solver.config,
            BodyMotionConfig(stages=config.stages, iterations_per_stage=config.iterations_per_stage,
                settle_iterations=config.settle_iterations, refresh_interval=config.refresh_interval,
                self_contact=config.self_contact, max_stage_displacement=config.max_stage_displacement))
        self.metrics = {}

    @torch.no_grad()
    def relax_initial(self, state, control):
        """Move from the original body to a clean target without teleporting through cloth."""
        configuration = self.joint.config
        self.joint.config = replace(configuration, self_contact=False)
        if self.config.target_origin == "animation":
            control = replace(control, body_current=control.body_next)
        state.velocity.zero_()
        for _ in range(self.config.initial_relaxation_steps):
            self.step(state, control)
        self.joint.config = configuration
        self.joint.snapshot = None
        for current in (state, self.body_state):
            current.velocity.zero_()
            current.frame = 0

    def update_rest(self, target):
        model = self.body_solver.model
        self.rest_target = target
        with wp.ScopedStream(_warp_stream(target.device)):
            wp.launch(update_body_rest, max(len(model.faces), len(model.bending_indices)), inputs=[
                _from_torch(target, dtype=wp.vec3), _from_torch(model.faces), _from_torch(model.bending_indices),
                _from_torch(model.dm_inverse), _from_torch(model.face_area), _from_torch(self.angles),
                _from_torch(self.weights), self.config.edge_ke])

    def body_gradient(self, candidate, inertial, current, target):
        solver = self.body_solver
        gradient = solver.energy.gradient(candidate, inertial, current, cloth_pairs=None)
        model = solver.model
        values = candidate.new_zeros((3, max(len(candidate), len(model.bending_indices), len(model.edges))))
        with wp.ScopedStream(_warp_stream(candidate.device)):
            wp.launch(body_tethers_and_bending, values.shape[1], inputs=[
                _from_torch(candidate, dtype=wp.vec3), _from_torch(target, dtype=wp.vec3), self.config.spring_stiffness,
                _from_torch(model.bending_indices), _from_torch(self.angles), _from_torch(self.weights),
                _from_torch(values), _from_torch(gradient, dtype=wp.vec3)])
            if self.config.neighbor_stiffness:
                wp.launch(body_displacement_springs, len(model.edges), inputs=[
                    _from_torch(candidate, dtype=wp.vec3), _from_torch(self.rest_target, dtype=wp.vec3),
                    _from_torch(model.edges), self.config.neighbor_stiffness,
                    _from_torch(values), _from_torch(gradient, dtype=wp.vec3)])
        return gradient, values.sum(1)

    def contact_gradient(self, cloth, body, previous):
        pairs, model = self.joint.snapshot.contacts, self.joint.model
        physics = self.solver.model.config
        current = torch.cat((cloth, body))
        count = len(pairs.vertex_ids) + len(pairs.first_edge_ids)
        values, gradient = current.new_zeros((2, count)), torch.zeros_like(current)
        if count:
            with wp.ScopedStream(_warp_stream(current.device)):
                wp.launch(joint_contact, count, inputs=[
                    _from_torch(current, dtype=wp.vec3), _from_torch(previous, dtype=wp.vec3),
                    _from_torch(model.faces), _from_torch(model.edges),
                    *[_from_torch(getattr(pairs, name)) for name in
                      ("vertex_ids", "face_ids", "first_edge_ids", "second_edge_ids")],
                    len(cloth), physics.cloth_contact_radius, physics.body_contact_radius,
                    physics.cloth_contact_stiffness, physics.body_contact_stiffness,
                    physics.cloth_friction_coefficient if physics.cloth_friction_coefficient is not None
                    else self.solver.model.material.friction_coefficient,
                    self.solver.model.material.friction_coefficient,
                    self.config.self_contact_radius, self.config.self_contact_stiffness,
                    physics.friction_smoothing_velocity * physics.timestep, physics.edge_parallel_epsilon,
                    _from_torch(values), _from_torch(gradient, dtype=wp.vec3)])
        if self.attachments is not None:
            ids, barycentric, offsets = self.attachments
            energy = self.solver.energy
            with wp.ScopedStream(_warp_stream(current.device)):
                wp.launch(attachment_reaction, len(energy.attachment_ids), inputs=[
                    _from_torch(cloth, dtype=wp.vec3), _from_torch(body, dtype=wp.vec3),
                    _from_torch(energy.targets, dtype=wp.vec3), _from_torch(energy.attachment_ids),
                    _from_torch(ids), _from_torch(barycentric, dtype=wp.vec3),
                    _from_torch(offsets, dtype=wp.vec3), energy.attachment_stiffness,
                    _from_torch(gradient, dtype=wp.vec3)])
        return gradient, values.sum(1)

    @torch.no_grad()
    def step(self, state, control):
        solver, config = self.solver, self.config
        bs, body_solver = self.body_state, self.body_solver
        dt = solver.model.config.timestep
        frame_body = self.positions.clone()
        previous = torch.cat((state.positions, frame_body))
        body_start = (control.body_current if config.target_origin == "animation" else frame_body)[self.ids]
        body_end = control.body_next[self.ids]
        self.update_rest(body_end)
        state.inertial = state.positions + dt * state.velocity
        bs.inertial = bs.positions + dt * math.exp(-config.velocity_damping * dt) * bs.velocity
        body_proposal = frame_body.clone()
        body_proposal[self.ids] = bs.inertial
        detections = self.joint.detections
        state.candidate, self.positions = self.joint.project(
            state.positions, frame_body, state.inertial, body_proposal)
        bs.candidate = self.positions[self.ids]
        for s in (state, bs):
            if s.history is None:
                s.history = solver.network.initial_history(s.positions[None])
        stages = config.stages
        if config.max_stage_displacement is not None:
            distance = float((body_end - body_start).norm(dim=-1).max())
            stages = max(stages, math.ceil(distance / config.max_stage_displacement))
        iterations = stages * config.iterations_per_stage + config.settle_iterations
        for iteration in range(iterations):
            stage = min(iteration // config.iterations_per_stage + 1, stages)
            target = torch.lerp(body_start, body_end, stage / stages)
            if self.targets is not None:
                solver.energy.targets = self.targets(self.positions)
            cloth_gradient = solver.energy.gradient(state.candidate, state.inertial, state.positions,
                cloth_pairs=None, external_forces=control.external_forces)
            body_gradient, body_values = self.body_gradient(bs.candidate, bs.inertial, bs.positions, target)
            contact_gradient, contact_values = self.contact_gradient(state.candidate, self.positions, previous)
            cloth_gradient += contact_gradient[:len(state.positions)]
            body_gradient += contact_gradient[len(state.positions):][self.ids]
            cloth_update, cloth_history = solver.network_update(dict(
                gradient=cloth_gradient[None], history=state.history, pinned=solver.model.pinned, graph=solver.graph))
            body_update, body_history = body_solver.network_update(dict(
                gradient=body_gradient[None], history=bs.history, pinned=body_solver.model.pinned, graph=body_solver.graph))
            before, body_before = state.candidate, bs.candidate
            body_proposal = control.body_next.clone()
            body_proposal[self.ids] = body_before + body_update[0]
            state.candidate, self.positions = self.joint.project(
                before, self.positions, before + cloth_update[0], body_proposal)
            bs.candidate = self.positions[self.ids]
            state.history = History(cloth_history.last_gradient, (state.candidate - before)[None], cloth_history.log_scale,
                                    cloth_history.older)
            bs.history = History(body_history.last_gradient, (bs.candidate - body_before)[None], body_history.log_scale,
                                 body_history.older)
        error = (self.positions[self.ids] - body_end).norm(dim=-1)
        self.metrics = dict(body_stages=stages, iterations=iterations,
            body_target_rms_mm=float(error.square().mean().sqrt() * 1000),
            body_target_p99_mm=float(torch.quantile(error, .99) * 1000), body_target_max_mm=float(error.max() * 1000),
            body_last_proposal_max_mm=float(body_update.norm(dim=-1).max() * 1000),
            body_last_update_max_mm=float((bs.candidate - body_before).norm(dim=-1).max() * 1000),
            joint_detections=self.joint.detections - detections)
        if self.targets is not None:
            solver.energy.targets = self.targets(self.positions)
        _, terms = solver.energy.evaluate(state.candidate, state.inertial, state.positions, cloth_pairs=None)
        _, body_terms = body_solver.energy.evaluate(bs.candidate, bs.inertial, bs.positions, cloth_pairs=None)
        _, body_values = self.body_gradient(bs.candidate, bs.inertial, bs.positions, body_end)
        _, contact_values = self.contact_gradient(state.candidate, self.positions, previous)
        terms.update(body_inertia=body_terms['inertia'], body_stretching=body_terms['stretching'])
        terms.update(body_springs=body_values[0], body_bending=body_values[1],
                     body_neighbor_springs=body_values[2],
                     joint_contact=contact_values[0], joint_friction=contact_values[1])
        state.collision_snapshot = self.joint.cloth_snapshot
        solver.finish(state)
        body_solver.finish(bs)
        return dict(zip(terms, torch.stack(tuple(terms.values())).tolist()))
