"""Evaluate independent trajectories together without topology groups in the iteration."""

import torch

from ..sim.state import History, CollisionSnapshot
from ..nn.features import MeshGraph, packed_node_features
from ..nn.local_frame import local_frames
from ..nn.cloth_state import cloth_state_inputs
from ..geometry.body_contact import query_body_batch
from ..geometry.collision import detect_batch
from ..solver.energy import BatchedEnergy, sum_gradients
from ..solver.dat import project_batch
from ..solver.solver_learned import CellResult


def join_graphs(graphs):
    edges, rows = [], []
    vertices = edge_count = 0
    for graph in graphs:
        edges.append(graph.edges + vertices)
        rows.append(graph.row_ptr[:-1] + edge_count)
        vertices += len(graph.row_ptr) - 1
        edge_count += graph.edges.shape[1]
    rows.append(graphs[-1].row_ptr.new_full((1,), edge_count))
    geometry = all(g.inverse_rest is not None for g in graphs)
    frames = all(g.rest_frame is not None for g in graphs)
    return MeshGraph(torch.cat(edges, 1), torch.cat(rows), max(g.max_degree for g in graphs),
                     torch.cat([g.inverse_rest for g in graphs]) if geometry else None,
                     torch.cat([g.log_rest for g in graphs]) if geometry else None,
                     torch.cat([g.rest_edge for g in graphs]) if frames else None,
                     torch.cat([g.rest_frame for g in graphs]) if frames else None)


@torch.no_grad()
def refresh_budget(group, positions, needs_refresh=None):
    solver = group[0].solver
    if not solver.refresh_on_budget:
        return False
    if needs_refresh is None:
        references = torch.stack([e.state.collision_snapshot.reference for e in group])
        needs_refresh = solver.dat.budget_exhausted(references, positions)
    rows = needs_refresh.nonzero().flatten().tolist()
    if not rows:
        return False
    references = positions[rows].detach().contiguous().clone()
    pairs = detect_batch([group[row].solver.detector for row in rows], references,
                         solver.config.collision_query_radius,
                         rest_exclusion_radius=solver.config.collision_rest_exclusion_radius)
    for row, reference, contacts in zip(rows, references, pairs):
        group[row].state.collision_snapshot = CollisionSnapshot(reference, contacts)
    return True


class TrainingBatch:
    def __init__(self, network):
        self.node_feature_mode = network.node_feature_mode
        self.per_node_scale = network.scale_mode == "per_node"
        self.use_current_gradient = network.use_current_gradient
        self.use_history_gradient = network.use_history_gradient
        self.use_history_update = network.use_history_update
        self.use_gradient_magnitude = network.use_gradient_magnitude
        self.use_pin_feature = network.use_pin_feature
        self.gradient_normalization = network.gradient_normalization
        self.history_update_normalization = network.history_update_normalization
        self.needs_positions = network.needs_positions
        self.needs_frames = network.needs_frames
        self.clip = network.equivariance == "none"
        self.feature_update_normalization = network.feature_update_normalization
        self.history_window = getattr(network, "history_window", 1)
        self.features = torch.compile(packed_node_features, dynamic=True)
        self.forward = torch.compile(network.forward_packed, dynamic=True)

    def project(self, group, proposal, candidate, sizes, finite_proposal):
        """Truncate the proposals with DAT. Returns the proposals and True if a contact snapshot changed.

        DAT does not apply to pinned vertices: they take their prescribed targets.
        """
        if not any(e.solver.dat is not None for e in group):
            return proposal, False
        projected, refreshed = [], False
        for row, (e, x, old) in enumerate(zip(group, proposal.split(sizes), candidate.split(sizes))):
            needs_refresh = None
            if e.solver.dat is not None:
                x = torch.where(finite_proposal[row], x, old)
                projection = e.solver.dat.project(e.state.collision_snapshot, x, old)
                x, needs_refresh = projection.positions, projection.needs_refresh
                if e.solver.has_pins:
                    x = x.index_copy(0, e.solver.pin_indices, e.control.pin_targets)
            refreshed |= refresh_budget([e], x[None], needs_refresh)
            projected.append(x)
        return torch.cat(projected), refreshed

    def iterate(self, episodes, selected, *, body_stiffness, cloth_stiffness):
        if not selected:
            return []
        group = [episodes[i] for i in selected]
        states = [e.state for e in group]
        sizes = [len(s.positions) for s in states]
        candidate, inertial, current = [torch.cat([getattr(s, name) for s in states]).detach()
                                                for name in ("candidate", "inertial", "positions")]
        pinned = torch.cat([e.solver.model.pinned for e in group])
        offset = 0
        pin_indices, pin_targets = [], []
        for e, size in zip(group, sizes):
            if e.solver.has_pins:
                pin_indices.append(e.solver.pin_indices + offset)
                pin_targets.append(e.control.pin_targets)
            offset += size
        pins = torch.cat(pin_indices) if pin_indices else None
        targets = torch.cat(pin_targets) if pin_targets else None
        if pins is not None:
            candidate[pins] = targets
        for e, position in zip(group, candidate.split(sizes)):
            state, solver = e.state, e.solver
            config = solver.config
            if config.collision_detection == "iterations" and (state.iteration + 1) % config.collision_detection_interval == 0:
                reference = position.detach().clone()
                pairs = solver.detector.detect(reference, config.collision_query_radius,
                                                rest_exclusion_radius=config.collision_rest_exclusion_radius)
                state.collision_snapshot = CollisionSnapshot(reference, pairs)
            refresh_budget([e], position[None])
        snapshots = [s.collision_snapshot for s in states]
        energy = BatchedEnergy(group, body_stiffness, cloth_stiffness)
        _, derivatives = energy.raw(candidate, inertial, current)
        forces = None
        if any(e.control.external_forces is not None for e in group):
            forces = torch.cat([e.control.external_forces if e.control.external_forces is not None
                                else torch.zeros_like(e.state.positions) for e in group])
        gradient = sum_gradients(derivatives, forces)
        graph = join_graphs([e.solver.graph for e in group])
        lengths = torch.tensor(sizes).to(candidate.device, non_blocking=True)
        node_ids = torch.repeat_interleave(torch.arange(len(sizes), device=candidate.device), lengths,
                                           output_size=len(candidate))
        # Normalisation groups of the network: the objects of each episode (the cloth, each tet body), as
        # SolverNeDO with scale_by "object". An episode with one object is one group, as before.
        group_counts = [len(e.solver.object_sizes) for e in group]
        group_lengths, group_ids = lengths, node_ids
        if sum(group_counts) != len(sizes):
            group_lengths = torch.tensor([n for e in group for n in e.solver.object_sizes]).to(candidate.device, non_blocking=True)
            group_ids = torch.repeat_interleave(torch.arange(len(group_lengths), device=candidate.device), group_lengths,
                                                output_size=len(candidate))
        history = History(torch.cat([s.history.last_gradient[0] for s in states]),
                          torch.cat([s.history.last_update[0] for s in states]),
                          (torch.cat([s.history.log_scale[0] for s in states]) if self.per_node_scale
                           else torch.cat([s.history.log_scale for s in states])),
                          torch.cat([s.history.older[0] for s in states]) if self.history_window > 1 else None)
        if self.node_feature_mode == "cloth_state":
            raw_gradient = gradient.detach().masked_fill(pinned[:, None], 0)
        else:
            features, raw_gradient = self.features(
                gradient=gradient, history=history, pinned=pinned,
                lengths=group_lengths, node_ids=group_ids,
                per_node_scale=self.per_node_scale,
                use_current_gradient=self.use_current_gradient,
                use_history_gradient=self.use_history_gradient,
                use_history_update=self.use_history_update,
                use_gradient_magnitude=self.use_gradient_magnitude,
                use_pin_feature=self.use_pin_feature,
                gradient_normalization=self.gradient_normalization,
                history_update_normalization=self.feature_update_normalization,
                clip=self.clip)
        if self.node_feature_mode != "optimizer":
            state_features = torch.cat([cloth_state_inputs(e.solver.model, x, e.state.positions)
                                        for e, x in zip(group, candidate.split(sizes))])
            features = (state_features if self.node_feature_mode == "cloth_state"
                        else torch.cat((features, state_features), -1))
        if self.needs_frames:
            updates, log_scales = self.forward(features, graph, history.log_scale, group_lengths, group_ids,
                                               None, local_frames(candidate, graph))
        else:
            updates, log_scales = (self.forward(features, graph, history.log_scale, group_lengths, group_ids, candidate)
                                   if self.needs_positions else self.forward(features, graph, history.log_scale, group_lengths, group_ids))
        scales = log_scales.detach().exp()
        valid_scale = (torch.isfinite(scales) & (scales >= torch.finfo(scales.dtype).tiny))
        if self.per_node_scale:
            valid_scale = torch.segment_reduce(valid_scale.all(-1).float(), "min",
                                                lengths=lengths, unsafe=True).bool()
        else:
            valid_scale = valid_scale.all(dim=(1, 2))
            if group_ids is not node_ids:
                valid_scale = torch.stack([valid.all() for valid in valid_scale.split(group_counts)])
        proposal = candidate + updates
        if pins is not None:
            proposal[pins] = targets
        finite_proposal = torch.segment_reduce(torch.isfinite(proposal).all(-1).float(), "min",
                                               lengths=lengths, unsafe=True).bool()
        proposal, refreshed = self.project(group, proposal, candidate, sizes, finite_proposal)
        if refreshed:
            energy = BatchedEnergy(group, body_stiffness, cloth_stiffness)
        after, terms = energy.evaluate(proposal, inertial, current, node_ids)
        if forces is not None:
            terms["external"] = torch.segment_reduce(-(forces * proposal).sum(-1), "sum", lengths=lengths, unsafe=True)
            after = after + terms["external"]
        flags = torch.stack((torch.isfinite(after) & finite_proposal, valid_scale), -1).cpu().tolist()
        if not all(finite and scale_ok for finite, scale_ok in flags):
            # Discard the shared graph: zero upstream weights do not isolate NaN derivatives.
            completed = []
            for index, e, (finite, scale_ok), snapshot in zip(selected, group, flags, snapshots):
                if finite and scale_ok:
                    e.state.collision_snapshot = snapshot
                    result = e.solver.iterate(e.state, e.control, body_stiffness=body_stiffness,
                                              cloth_stiffness=cloth_stiffness if e.cloth_contact else 0.)
                    completed.append((index, result))
            return completed
        positions = proposal.split(sizes)
        gradients = raw_gradient.split(sizes)
        updates = (proposal - candidate).split(sizes)
        histories = ([scale[None] for scale in log_scales.split(sizes)] if self.per_node_scale
                     else log_scales.split(group_counts))
        olders = ([older[None] for older in history.shifted().split(sizes)] if self.history_window > 1
                  else [None] * len(sizes))
        return [(index, CellResult(positions[row], History(gradients[row][None], updates[row][None],
                                                          histories[row], olders[row]), after[row],
                                   {name: value[row] for name, value in terms.items()}))
                for row, index in enumerate(selected)]


@torch.no_grad()
def prepare_batch(episodes):
    groups = {}
    for episode in episodes:
        model = episode.solver.model
        groups.setdefault((model.rest.data_ptr(), episode.sequence.source), []).append(episode)
    for group in groups.values():
        solver = group[0].solver
        positions = torch.stack([e.state.positions for e in group])
        velocity = torch.stack([e.state.velocity for e in group])
        contacts = query_body_batch([e.solver.body_query for e in group], positions,
                                    torch.stack([e.control.body_next for e in group]),
                                    torch.stack([e.control.body_current for e in group]))
        timesteps = torch.stack([e.solver.timestep for e in group])[:, None, None]
        inertial = positions + timesteps * velocity
        if solver.has_pins:
            inertial[:, solver.pin_indices] = torch.stack([e.control.pin_targets for e in group])

        def detect(reference):
            reference = reference.detach().contiguous().clone()
            pairs = detect_batch([e.solver.detector for e in group], reference,
                                 solver.config.collision_query_radius,
                                 rest_exclusion_radius=solver.config.collision_rest_exclusion_radius)
            for row, episode in enumerate(group):
                episode.state.collision_snapshot = CollisionSnapshot(reference[row], pairs[row])

        if solver.dat is not None or solver.config.collision_detection != "pre_post_init":
            detect(positions)
        candidate = inertial
        needs_refresh = None
        if solver.dat is not None:
            projection = project_batch(solver.dat, [e.state.collision_snapshot for e in group], inertial, positions)
            candidate, needs_refresh = projection.positions, projection.needs_refresh
            if solver.has_pins:                                            # DAT does not apply to pinned vertices
                candidate = candidate.index_copy(1, solver.pin_indices, inertial[:, solver.pin_indices])
        refresh_budget(group, candidate, needs_refresh)
        if solver.config.collision_detection == "pre_post_init":
            detect(candidate)
        for row, episode in enumerate(group):
            state = episode.state
            state.body_contact = contacts[row]
            state.inertial, state.candidate = inertial[row], candidate[row]
            state.iteration = 0
            if state.history is None:
                state.history = episode.solver.initial_history(state.positions)
