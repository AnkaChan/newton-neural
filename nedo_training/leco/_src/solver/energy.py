import torch
from torch.autograd.function import once_differentiable
import warp as wp

from ..geometry.collision_kernels import _from_torch, _warp_stream
from .kernels import (physical_energy, physical_gradient, physical_values,
                      physical_energy_batch, EnergyTrajectory,
                      sum_gradients as _sum_gradients, weighted_gradients)
from .launch import KernelCache
from .tet_elasticity import TET_TERM_NAMES, TetTrajectory, tet_energy, tet_energy_batch


# The two damping terms are the last rows: they are zero when material.tri_kd and material.edge_kd are zero.
TERM_NAMES = ("inertia", "stretching", "bending", "gravity", "body_contact", "body_friction",
              "cloth_contact", "cloth_friction", "stretching_damping", "bending_damping")


def _stretching_coefficients(material):
    bulk = material.tri_ka + material.tri_ke
    rest_stress = material.tri_ke * (1 - bulk / max(bulk, 1e-6))
    slope = (bulk * (1e-10 - 1) - material.tri_ke + rest_stress) / (2e-10)
    return bulk, rest_stress, slope


def _damping_coefficients(material, timestep):
    """Kernel factors of the VBD damping: tri_kd / timestep, and edge_kd / timestep as a multiple of the
    bending weight edge_ke * rest edge length."""
    return material.tri_kd / timestep, material.edge_kd / (material.edge_ke * timestep)


def sum_gradients(gradients, external_forces=None):
    result = gradients.new_empty(gradients.shape[1:])
    forces = result.new_empty((0, 3)) if external_forces is None else external_forces
    with wp.ScopedStream(_warp_stream(result.device), sync_enter=False, sync_exit=False):
        wp.launch(_sum_gradients, len(result), inputs=[_from_torch(gradients, dtype=wp.vec3),
            _from_torch(forces, dtype=wp.vec3), _from_torch(result, dtype=wp.vec3)])
    return result


class _EnergyTerms(torch.autograd.Function):
    """Attach local physical derivatives to the learned proposal; first order only."""

    @staticmethod
    def forward(ctx, candidate, values, gradients, node_ids):
        ctx.save_for_backward(gradients, node_ids)
        return values

    @staticmethod
    @once_differentiable
    def backward(ctx, weights):
        gradients, node_ids = ctx.saved_tensors
        result = gradients.new_empty(gradients.shape[1:])
        if node_ids is None:
            node_ids = result.new_empty(0, dtype=torch.int64)
        weights = weights.reshape(-1, gradients.shape[0])
        with wp.ScopedStream(_warp_stream(result.device), sync_enter=False, sync_exit=False):
            wp.launch(weighted_gradients, len(result), inputs=[_from_torch(gradients, dtype=wp.vec3),
                _from_torch(weights), _from_torch(node_ids), _from_torch(result, dtype=wp.vec3)])
        return result, None, None, None


class Energy:
    """CUDA physical objective with frozen contact geometry during differentiation.

    Geometry and friction loads are refreshed at every evaluated position.
    Each evaluation owns its outputs so later calls cannot overwrite backward data.
    """

    def __init__(self, model):
        if model.rest.device.type != "cuda" or model.rest.dtype != torch.float32:
            raise ValueError("the physical solver requires CUDA float32 tensors")
        wp.init()
        self.model = model
        self.kernels = KernelCache()
        self.launch_size = wp.get_device(str(model.rest.device)).sm_count * 2 * 256
        self.empty_vectors = model.rest.new_empty((0, 0, 3))
        self.empty_indices = _from_torch(model.faces.new_empty(0))
        self.empty_counts = _from_torch(model.faces.new_empty(0, dtype=torch.int32))
        self.empty_values = model.rest.new_empty((0, 0))
        self.empty_gradients = model.rest.new_empty((0, 0, 3))
        self.static = [_from_torch(tensor) for tensor in (
            model.vertex_mass, model.faces, model.dm_inverse, model.face_area,
            model.bending_indices, model.bending_weight, model.edges)]
        # With tets the objective has the rows of TET_TERM_NAMES after the rows of TERM_NAMES.
        self.term_names, self.tets = TERM_NAMES, None
        if model.tets is not None:
            self.term_names = TERM_NAMES + TET_TERM_NAMES
            self.tets = [_from_torch(model.tets), _from_torch(model.tet_dm_inverse, dtype=wp.mat33),
                         _from_torch(model.tet_materials)]

    @torch.no_grad()
    def _evaluate(self, candidate, inertial, current, body_contact=None,
                  *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
                  compute_values=True, compute_gradients=True, pair_counts=None):
        model = self.model
        config, material = model.config, model.material
        body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        cloth_friction = (material.friction_coefficient if config.cloth_friction_coefficient is None
                          else config.cloth_friction_coefficient)
        pairs = cloth_pairs
        pair_count = 0 if pairs is None or cloth_k == 0 else len(pairs.vertex_ids) + len(pairs.first_edge_ids)
        count = max(len(candidate), len(model.faces), len(model.bending_indices), pair_count)
        # Contact candidates need launch threads, not a dense value row per pair.
        bins = max(len(candidate), len(model.faces), len(model.bending_indices),
                   0 if self.tets is None else len(model.tets))
        values = candidate.new_zeros((len(self.term_names), bins)) if compute_values else self.empty_values
        gradients = (candidate.new_zeros((len(self.term_names), len(candidate), 3)) if compute_gradients
                     else self.empty_gradients)
        mass, faces, dm, area, hinges, bending_weight, edges = self.static
        x, inertia, previous = [self.kernels.array(name, t, wp.vec3) for name, t in
                                zip(("candidate", "inertial", "current"), (candidate, inertial, current))]
        outputs = [_from_torch(values), _from_torch(gradients, dtype=wp.vec3)]
        body = [self.empty_vectors] * 3 if body_contact is None else [
            body_contact.collision_points, body_contact.collision_displacement, body_contact.collision_normals]
        body = [self.kernels.array(name, t, wp.vec3) for name, t in
                zip(("body_points", "body_displacement", "body_normals"), body)]
        epsilon = config.friction_smoothing_velocity * config.timestep
        bulk, rest_stress, slope = _stretching_coefficients(material)
        ids = [self.empty_indices] * 4 if pairs is None else [
            self.kernels.array(name, getattr(pairs, name)) for name in
            ("vertex_ids", "face_ids", "first_edge_ids", "second_edge_ids")]
        kernel = physical_energy if compute_values and compute_gradients else (
            physical_values if compute_values else physical_gradient)
        counts = self.empty_counts if pair_counts is None else self.kernels.array('pair_counts', pair_counts)
        launch_size = min(count, self.launch_size)
        with wp.ScopedStream(_warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.kernels.launch(kernel, launch_size, inputs=[
                x, inertia, previous, mass, faces, dm, area, hinges, bending_weight, edges, *ids, *body,
                config.timestep, config.gravity, config.gravity_axis, material.tri_ke, bulk,
                rest_stress, slope, *_damping_coefficients(material, config.timestep), config.body_contact_radius, body_k, config.body_contact_min_distance,
                config.body_contact_potential == "cubic", config.cloth_contact_radius, cloth_k,
                config.cloth_contact_potential == "cubic", material.friction_coefficient, cloth_friction, epsilon,
                config.edge_parallel_epsilon, not config.undirected_edge_contacts, counts, launch_size, *outputs])
            if self.tets is not None:
                rows = len(TERM_NAMES)
                wp.launch(tet_energy, len(model.tets), inputs=[x, previous, *self.tets, config.timestep,
                          _from_torch(values[rows:]), _from_torch(gradients[rows:], dtype=wp.vec3)], device=x.device)
        return values.sum(1) if compute_values else None, gradients

    def evaluate(self, candidate, *args, **kwargs):
        differentiate = torch.is_grad_enabled() and candidate.requires_grad
        values, gradients = self._evaluate(candidate, *args, compute_gradients=differentiate, **kwargs)
        if differentiate:
            values = _EnergyTerms.apply(candidate, values, gradients, None)
        return values.sum(), dict(zip(self.term_names, values.unbind()))

    def gradient(self, candidate, *args, external_forces=None, **kwargs):
        _, gradients = self._evaluate(candidate, *args, compute_values=False, **kwargs)
        return sum_gradients(gradients, external_forces)

    def terms(self, *args, **kwargs):
        return self.evaluate(*args, **kwargs)[1]

    def __call__(self, *args, **kwargs):
        return self.evaluate(*args, **kwargs)[0]

    def value_and_gradient(self, candidate, *args, **kwargs):
        values, gradients = self._evaluate(candidate, *args, **kwargs)
        return values.sum(), sum_gradients(gradients), dict(zip(self.term_names, values.unbind()))


class BatchedEnergy:
    """Independent meshes share a launch; array descriptors retain local indices."""

    def __init__(self, episodes, body_stiffness, cloth_stiffness):
        if any(e.solver.model.config.undirected_edge_contacts for e in episodes):
            raise NotImplementedError("undirected_edge_contacts is an inference option; the batched energy needs directed pairs")
        self.sizes = [len(e.solver.model.rest) for e in episodes]
        self.bins = max(max(len(e.solver.model.rest), len(e.solver.model.faces),
                            len(e.solver.model.bending_indices)) for e in episodes)
        self.count = self.bins
        self.trajectories = []
        # Episodes with tets, by row: a second launch writes their rows of TET_TERM_NAMES.
        self.tets = {}
        for row, episode in enumerate(episodes):
            model = episode.solver.model
            if model.tets is not None:
                tet = self.tets[row] = TetTrajectory()
                tet.tets, tet.dm_inverse, tet.materials = episode.solver.energy.tets
                tet.dt = model.config.timestep
                self.bins = max(self.bins, len(model.tets))
            t = EnergyTrajectory()
            for name, array in zip(("mass", "faces", "dm", "area", "hinges", "bending_weight", "edges"),
                                   episode.solver.energy.static):
                setattr(t, name, array)
            contact = episode.state.body_contact
            cache = episode.solver.energy.kernels
            for name, field in (("points", "collision_points"), ("body_displacement", "collision_displacement"),
                                ("normals", "collision_normals")):
                setattr(t, name, cache.array("packed_" + name, getattr(contact, field), wp.vec3))
            pairs = episode.state.collision_snapshot.contacts
            for name, field in (("vertices", "vertex_ids"), ("face_ids", "face_ids"),
                                ("first_edges", "first_edge_ids"), ("second_edges", "second_edge_ids")):
                setattr(t, name, cache.array("packed_" + name, getattr(pairs, field)))
            m, c = model.material, model.config
            t.dt = c.timestep
            t.epsilon = c.friction_smoothing_velocity * c.timestep
            t.mu = m.tri_ke
            t.bulk, t.rest_stress, t.slope = _stretching_coefficients(m)
            t.tri_damping, t.bend_damping = _damping_coefficients(m, c.timestep)
            t.body_friction = m.friction_coefficient
            t.cloth_friction = m.friction_coefficient if c.cloth_friction_coefficient is None else c.cloth_friction_coefficient
            t.body_k = body_stiffness
            t.cloth_k = cloth_stiffness if episode.cloth_contact else 0.
            t.count = max(len(model.rest), len(model.faces), len(model.bending_indices),
                          len(pairs.vertex_ids) + len(pairs.first_edge_ids))
            self.count = max(self.count, t.count)
            self.trajectories.append(t)
        self.term_names = TERM_NAMES + TET_TERM_NAMES if self.tets else TERM_NAMES
        self.tet_count = max((tet.tets.shape[0] for tet in self.tets.values()), default=0)
        c = episodes[0].solver.model.config
        self.constants = [c.gravity, c.gravity_axis,
                          c.body_contact_radius, c.body_contact_min_distance, c.body_contact_potential == "cubic",
                          c.cloth_contact_radius, c.cloth_contact_potential == "cubic",
                          c.edge_parallel_epsilon]

    @torch.no_grad()
    def raw(self, candidate, inertial, current):
        values = candidate.new_zeros((len(self.sizes), len(self.term_names), self.bins))
        gradients = candidate.new_zeros((len(self.term_names), len(candidate), 3))
        offset = 0
        for row, (t, size) in enumerate(zip(self.trajectories, self.sizes)):
            for name, tensor in (("x", candidate), ("inertial", inertial), ("current", current)):
                setattr(t, name, _from_torch(tensor[offset:offset + size], dtype=wp.vec3))
            t.values = _from_torch(values[row])
            t.gradients = _from_torch(gradients[:, offset:offset + size], dtype=wp.vec3)
            if row in self.tets:
                tet = self.tets[row]
                tet.x, tet.current = t.x, t.current
                tet.values = _from_torch(values[row, len(TERM_NAMES):])
                tet.gradients = _from_torch(gradients[len(TERM_NAMES):, offset:offset + size], dtype=wp.vec3)
            offset += size
        with wp.ScopedStream(_warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            trajectories = wp.array(self.trajectories, dtype=EnergyTrajectory, device=str(candidate.device))
            wp.launch(physical_energy_batch, (len(self.sizes), self.count), inputs=[trajectories, *self.constants])
            if self.tets:
                tets = wp.array(list(self.tets.values()), dtype=TetTrajectory, device=str(candidate.device))
                wp.launch(tet_energy_batch, (len(self.tets), self.tet_count), inputs=[tets])
        return values.sum(-1), gradients

    def evaluate(self, candidate, inertial, current, node_ids):
        values, gradients = self.raw(candidate, inertial, current)
        values = _EnergyTerms.apply(candidate, values, gradients, node_ids)
        return values.sum(-1), dict(zip(self.term_names, values.unbind(1)))
