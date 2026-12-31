from dataclasses import dataclass

import torch

from ..config import SolverConfig
from ..geometry.body_contact import BodyContactQuery
from ..geometry.collision import Detector, SurfaceDetector
from ..nn.features import MeshGraph, packed_node_features
from ..nn.cloth_state import cloth_state_inputs
from ..nn.inference_graph import InferenceGraph
from ..nn.local_frame import local_frames, with_rest_frames
from ..sim.control import Control
from ..sim.state import CollisionSnapshot, History, State
from .dat import DAT, truncated_log_scale
from .energy import Energy, sum_gradients


@dataclass(frozen=True)
class CellResult:
    positions: torch.Tensor
    history: History
    after: torch.Tensor | None
    terms: dict[str, torch.Tensor]
    gradient: torch.Tensor | None = None


class SolverLearned:
    """Static solver resources; each trajectory owns its State and Control."""

    def __init__(self, model, network, body_faces, *, config=None, predictor_attempts=None):
        self.model, self.network = model, network
        self.pin_indices = model.pinned.nonzero().flatten()
        self.has_pins = self.pin_indices.numel() > 0
        self.config = config or SolverConfig()
        incremental = self.config.dat and self.config.dat_mode == "incremental"
        if predictor_attempts is None:
            predictor_attempts = 8 if incremental and not network.training else 1
        if type(predictor_attempts) is not int or not 1 <= predictor_attempts <= 8:
            raise ValueError("predictor_attempts must be between 1 and 8")
        self.predictor_attempts = predictor_attempts if incremental else 1
        if not network.training:
            network.to(dtype=getattr(torch, self.config.inference_dtype))
        if self.config.collision_query_radius < model.config.cloth_contact_radius:
            raise ValueError("collision query radius must cover the cloth contact radius")
        if self.config.truncated_scale and getattr(network, "scale_mode", None) != "per_node":
            raise ValueError("truncated_scale requires network.scale_mode: per_node")
        self.truncation_scales = None
        self.inference_graph = None
        self.iteration_graph = None
        self.energy = Energy(model)
        if model.tets is not None and network.state_features is not None:
            raise NotImplementedError("the cloth-state features have no inputs for tets")
        # With tets the interior vertices are no contact queries, and the graph has every tet edge.
        self.detector = (Detector if model.tets is None else SurfaceDetector)(
            model, broad_phase=self.config.collision_broad_phase)
        self.body_query = BodyContactQuery(body_faces) if len(body_faces) else None
        self.timestep = model.rest.new_tensor(model.config.timestep)
        graph_edges, graph_edge_length = model.graph_edges()
        # The start step scale of the network can be a multiple of this length (network.initial_scale_unit: edge).
        self.mean_edge_length = (float(graph_edge_length.mean())
                                 if getattr(network, "initial_scale_unit", "meter") == "edge" else None)
        # Normalisation groups of the network: the objects of the model, as SolverNeDO with scale_by "object".
        self.object_sizes = model.object_sizes or (len(model.rest),)
        self.object_lengths = self.object_ids = None
        if len(self.object_sizes) > 1:
            self.object_lengths = torch.tensor(self.object_sizes, device=model.rest.device)
            self.object_ids = torch.repeat_interleave(torch.arange(len(self.object_sizes), device=model.rest.device),
                                                      self.object_lengths)
        loops = torch.arange(len(model.rest), device=model.rest.device).expand(2, -1)
        edges = torch.cat((graph_edges.T, graph_edges.T.flip(0), loops), dim=1)
        self.graph = MeshGraph.build(edges, len(model.rest), rest=model.rest)
        if getattr(network, "needs_frames", False):
            self.graph = with_rest_frames(self.graph, model.rest, model.faces, model.config.gravity_axis)
        self.dat = DAT(model, query_radius=self.config.collision_query_radius,
                       gamma=self.config.dat_gamma, mode=self.config.dat_mode) if self.config.dat else None

    @torch.no_grad()
    def detect(self, reference):
        """Freeze one candidate pool for cloth contact, friction, and DAT."""
        reference = reference.detach().contiguous().clone()
        contacts = self.detector.detect(
            reference, self.config.collision_query_radius, complete=not self.network.training,
            rest_exclusion_radius=self.config.collision_rest_exclusion_radius)
        return CollisionSnapshot(reference, contacts)

    def constrain(self, positions, control):
        if not self.has_pins:
            return positions
        result = positions.clone()
        result[self.pin_indices] = control.pin_targets
        return result

    @property
    def refresh_on_budget(self):
        return self.dat is not None and (self.config.dat_mode == "incremental" or self.config.collision_detection == "dynamic")

    def _truncate(self, state, proposed, *, attempts=1):
        if self.dat is None:
            return proposed
        current = state.positions if state.candidate is None else state.candidate
        for _ in range(attempts):
            projection = self.dat.project(state.collision_snapshot, proposed, current)
            current = projection.positions
            self.truncation_scales = projection.scales
            if not self.refresh_on_budget or not projection.needs_refresh[0]:
                break
            state.collision_snapshot = self.detect(current)
        return current

    def initial_candidate(self, state, inertial, control):
        """Use the velocity predictor unless the solver provides another initializer."""
        return inertial

    @torch.no_grad()
    def prepare(self, state: State, control: Control):
        """Cache body geometry for the frame and initialize the cloth candidate."""
        state.body_contact = (self.body_query.query(state.positions, control.body_next, control.body_current)
                              if self.body_query is not None else None)
        dt = self.model.config.timestep
        state.inertial = self.constrain(
            state.positions + dt * state.velocity, control)
        if self.dat is not None or self.config.collision_detection != "pre_post_init":
            if not self.config.reuse_collision_snapshot or state.collision_snapshot is None:
                state.collision_snapshot = self.detect(state.positions)
        target = self.initial_candidate(state, state.inertial, control)
        state.candidate = self._truncate(state, target, attempts=self.predictor_attempts).detach()
        if self.config.collision_detection == "pre_post_init":
            state.collision_snapshot = self.detect(state.candidate)
        state.iteration = 0
        if state.history is None:
            state.history = self.initial_history(state.positions)

    def initial_history(self, positions):
        """History of the first iteration; a model with several objects has one step scale per object."""
        history = self.network.initial_history(positions[None], self.mean_edge_length)
        if self.object_ids is not None and getattr(self.network, "scale_mode", None) != "per_node":
            history.log_scale = history.log_scale.repeat(len(self.object_sizes), 1, 1)
        return history

    def network_inputs(self, state: State, control: Control, *, body_stiffness=None,
                       cloth_stiffness=None, gradient=None):
        candidate = self.constrain(state.candidate.detach(), control)
        if (self.config.collision_detection == "iterations"
                and (state.iteration + 1) % self.config.collision_detection_interval == 0):
            state.collision_snapshot = self.detect(candidate)
            gradient = None
        contact = state.body_contact
        pairs = state.collision_snapshot.contacts
        kwargs = dict(cloth_stiffness=cloth_stiffness, body_stiffness=body_stiffness,
                      cloth_pairs=pairs)
        if gradient is None:
            gradient = self.energy.gradient(
                candidate, state.inertial, state.positions, contact,
                external_forces=control.external_forces, **kwargs)
        elif control.external_forces is not None:
            gradient = sum_gradients(gradient[None], control.external_forces)
        inputs = dict(gradient=gradient[None], history=state.history,
                      pinned=self.model.pinned, graph=self.graph)
        if self.network.state_features is not None:
            inputs["state_features"] = cloth_state_inputs(self.model, candidate, state.positions)[None]
        if getattr(self.network, "needs_positions", False):
            inputs["positions"] = candidate[None]
        if getattr(self.network, "needs_frames", False):
            inputs["frames"] = local_frames(candidate, self.graph)[None]
        return inputs

    def evaluate_update(self, state, control, update, history, *, body_stiffness=None,
                        cloth_stiffness=None, compute_energy=True, compute_gradient=True):
        candidate = self.constrain(state.candidate.detach(), control)
        contact = state.body_contact
        proposal = self.constrain(candidate + update[0], control)
        proposal = self._truncate(state, proposal)
        kwargs = dict(cloth_stiffness=cloth_stiffness, body_stiffness=body_stiffness,
                      cloth_pairs=state.collision_snapshot.contacts)
        gradient = None
        if torch.is_grad_enabled():
            after, terms = self.energy.evaluate(proposal, state.inertial, state.positions, contact, **kwargs)
        elif not compute_energy:
            after, terms = None, {}
            if compute_gradient:
                gradient = self.energy.gradient(proposal, state.inertial, state.positions, contact, **kwargs)
        elif compute_gradient:
            after, gradient, terms = self.energy.value_and_gradient(
                proposal, state.inertial, state.positions, contact, **kwargs)
        else:
            after, terms = self.energy.evaluate(proposal, state.inertial, state.positions, contact, **kwargs)
        if after is not None and control.external_forces is not None:
            terms["external"] = -(control.external_forces * proposal).sum()
            after = after + terms["external"]
        log_scale = history.log_scale
        if self.config.truncated_scale:
            log_scale = truncated_log_scale(log_scale[0], self.truncation_scales)[None]
        history = History(history.last_gradient, (proposal - candidate)[None], log_scale, history.older)
        return CellResult(proposal, history, after, terms, gradient)

    def network_update(self, inputs):
        if self.object_ids is not None:
            return self._object_update(inputs)
        if self.config.cuda_graph and not self.network.training and not torch.is_grad_enabled():
            if self.inference_graph is None:
                self.inference_graph = InferenceGraph(self.network, inputs)
            update, history = self.inference_graph(inputs)
        else:
            update, history = self.network(**inputs)
        return update, history

    def _object_update(self, inputs):
        """Several objects: the packed network path with one normalisation group per object, as TrainingBatch."""
        network, history = self.network, inputs["history"]
        per_node = network.scale_mode == "per_node"
        packed = History(history.last_gradient[0], history.last_update[0],
                         history.log_scale[0] if per_node else history.log_scale,
                         None if history.older is None else history.older[0])
        features, raw_gradient = packed_node_features(
            gradient=inputs["gradient"][0], history=packed, pinned=inputs["pinned"],
            lengths=self.object_lengths, node_ids=self.object_ids, per_node_scale=per_node,
            use_current_gradient=network.use_current_gradient, use_history_gradient=network.use_history_gradient,
            use_history_update=network.use_history_update, use_gradient_magnitude=network.use_gradient_magnitude,
            use_pin_feature=network.use_pin_feature, gradient_normalization=network.gradient_normalization,
            history_update_normalization=network.feature_update_normalization, clip=network.equivariance == "none")
        positions, frames = inputs.get("positions"), inputs.get("frames")
        update, log_scale = network.forward_packed(
            features, self.graph, packed.log_scale, self.object_lengths, self.object_ids,
            None if positions is None else positions[0], None if frames is None else frames[0])
        return update[None], History(raw_gradient[None], update[None], log_scale[None] if per_node else log_scale,
                                     history.shifted())

    def iterate(self, state: State, control: Control, *, body_stiffness=None,
                cloth_stiffness=None, gradient=None, compute_energy=True, compute_gradient=True) -> CellResult:
        kwargs = dict(body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)
        update, history = self.network_update(self.network_inputs(state, control, gradient=gradient, **kwargs))
        return self.evaluate_update(state, control, update, history, compute_energy=compute_energy,
                                    compute_gradient=compute_gradient, **kwargs)

    @torch.no_grad()
    def accept(self, state: State, result: CellResult):
        state.candidate = result.positions.detach()
        state.history = result.history.detach()
        state.iteration += 1

    @torch.no_grad()
    def finish(self, state: State):
        state.velocity = ((state.candidate - state.positions) / self.model.config.timestep).detach()
        state.positions = state.candidate.detach()
        state.candidate = state.inertial = None
        if not self.config.reuse_collision_snapshot:
            state.collision_snapshot = None
        state.body_contact = None
        state.iteration = 0
        state.frame += 1

    @torch.no_grad()
    def step(self, state: State, control: Control, *, body_stiffness=None, cloth_stiffness=None,
             compute_energy=True):
        if self.config.cuda_graph and not self.network.training:
            graph = self.iteration_graph
            prepare = (graph is not None and graph.prepare_in_graph and state.history is not None
                       and state.collision_snapshot is not None
                       and graph.key == (body_stiffness, cloth_stiffness, self.model.pinned._version,
                                         control.external_forces is None)
                       and graph.fits(state.collision_snapshot))
            if not prepare:
                self.prepare(state, control)
            return self._step_graph(state, control, body_stiffness=body_stiffness,
                                    cloth_stiffness=cloth_stiffness, compute_energy=compute_energy,
                                    prepare=prepare)
        if self.config.body_window() > 1:
            raise NotImplementedError("body_interpolation_window needs the captured step graph (cuda_graph, inference)")
        self.prepare(state, control)
        gradient = None
        for iteration in range(self.config.iterations):
            last = iteration == self.config.iterations - 1
            result = self.iterate(state, control, body_stiffness=body_stiffness,
                                  cloth_stiffness=cloth_stiffness, gradient=gradient,
                                  compute_energy=last and compute_energy, compute_gradient=not last)
            self.accept(state, result)
            # The next iteration has the same physical state and controls.
            gradient = result.gradient
        self.finish(state)
        if not compute_energy:
            return {}
        values = torch.stack(tuple(result.terms.values())).tolist()
        return dict(zip(result.terms, values))

    def _step_graph(self, state, control, *, body_stiffness, cloth_stiffness, compute_energy, prepare=False):
        from .iteration_graph import IterationGraph

        key = (body_stiffness, cloth_stiffness, self.model.pinned._version,
               control.external_forces is None)
        loaded = False
        while state.iteration < self.config.iterations:
            limit = self.config.iterations
            if self.config.collision_detection == 'iterations':
                interval = self.config.collision_detection_interval
                if (state.iteration + 1) % interval == 0:
                    state.collision_snapshot = self.detect(self.constrain(state.candidate, control))
                limit = min(limit, ((state.iteration + 1) // interval + 1) * interval - 1)
            graph = self.iteration_graph
            if graph is None or graph.key != key or not graph.fits(state.collision_snapshot):
                if loaded:
                    graph.store(state)
                graph = self.iteration_graph = IterationGraph(self, state, control,
                    body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)
                loaded = False
            if not loaded:
                graph.load(state, control, prepare=prepare)
                prepare = False
                loaded = True
            graph.load_snapshot(state.collision_snapshot)
            state.iteration, refresh = graph.run(limit)
            state.candidate = graph.state.candidate
            if refresh:
                state.collision_snapshot = self.detect(state.candidate)
        graph.store(state)
        if not compute_energy:
            self.finish(state)
            return {}
        _, terms = self.energy.evaluate(state.candidate, state.inertial, state.positions, state.body_contact,
            cloth_pairs=state.collision_snapshot.contacts, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)
        if control.external_forces is not None:
            terms['external'] = -(control.external_forces * state.candidate).sum()
        self.finish(state)
        return dict(zip(terms, torch.stack(tuple(terms.values())).tolist()))
