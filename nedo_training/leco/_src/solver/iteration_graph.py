"""Run physical steps on the GPU, returning to the host when candidate storage must grow."""
from copy import copy
from dataclasses import replace
from weakref import proxy

import torch
import triton
import warp as wp

from ..sim.contacts import CollisionInfo
from ..sim.state import CollisionSnapshot, History, State
from ..nn.cloth_state import cloth_state_inputs
from ..nn.local_frame import local_frames
from ..geometry.collision_kernels import _stream_from_torch
from ..geometry.collision_grid_kernels import pack
from .dat import TRUNCATED_SCALE_FLOOR
from .sewing import SewingEnergy


@wp.kernel(enable_backward=False)
def _interpolate_body(points: wp.array[wp.vec3], displacement: wp.array[wp.vec3], status: wp.array[int], window: int,
                      stage_points: wp.array[wp.vec3], stage_displacement: wp.array[wp.vec3]):
    """Body contact planes at the share of the step motion that belongs to the current iteration."""
    i = wp.tid()
    share = wp.min(float(status[0] + 1) / float(window), 1.0)
    stage_points[i] = points[i] - (1.0 - share) * displacement[i]
    stage_displacement[i] = share * displacement[i]


@wp.kernel
def _accept(previous: wp.array[wp.vec3], proposed: wp.array[wp.vec3], gradient: wp.array[wp.vec3],
            scale: wp.array[wp.vec3], positions: wp.array[wp.vec3], last_gradient: wp.array[wp.vec3],
            last_update: wp.array[wp.vec3], log_scale: wp.array[wp.vec3],
            status: wp.array[int], condition: wp.array[int], refresh: wp.array[int], refresh_on_budget: bool,
            factors: wp.array[float], floor: float):
    i = wp.tid()
    last_update[i] = proposed[i] - previous[i]
    last_gradient[i] = gradient[i]
    positions[i] = proposed[i]
    if i < log_scale.shape[0]:
        value = scale[i]
        if floor > 0.0:
            # truncated_scale: one step scale per vertex, lowered by the share of the update DAT kept
            change = wp.log(wp.max(factors[i], floor))
            value = value + wp.vec3(change, change, change)
        log_scale[i] = value
    if i == 0:
        status[0] += 1
        status[1] = refresh[0] if refresh_on_budget else 0
        condition[0] = wp.int32(status[0] < status[2] and status[1] == 0)


@wp.kernel
def _check_capacity(summary: wp.array[wp.int64], vertex_capacity: int, edge_capacity: int,
                    vertex_rows: int, edge_rows: int,
                    safe: wp.array[int], overflow: wp.array[int], status: wp.array[int], condition: wp.array[int]):
    fits = summary[0] <= wp.int64(vertex_capacity) and summary[2] <= wp.int64(edge_capacity)
    fits = fits and (summary[1] <= wp.int64(vertex_rows))
    fits = fits and (summary[3] <= wp.int64(edge_rows))
    safe[0] = wp.int32(fits)
    overflow[0] = wp.int32(not fits)
    status[1] = wp.int32(not fits)
    if not fits:
        condition[0] = 0
    status[3] = 1
    status[4] = wp.int32(summary[0])
    status[5] = wp.int32(summary[2])


@wp.kernel(enable_backward=False)
def _full_vertices(vertices: wp.array[wp.int64], surface: wp.array[wp.int64], counts: wp.array[int]):
    i = wp.tid()
    if i < counts[0]:
        vertices[i] = surface[vertices[i]]


def _copy_history(history):
    return History(history.last_gradient.clone(), history.last_update.clone(), history.log_scale.clone(),
                   None if history.older is None else history.older.clone())


class IterationGraph:
    def __init__(self, solver, state, control, *, body_stiffness, cloth_stiffness):
        # Release graph pools with the owning solver, not during a later capture's GC.
        self.solver = proxy(solver)
        self.parameters = dict(body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)
        self.key = (body_stiffness, cloth_stiffness, solver.model.pinned._version,
                    control.external_forces is None)
        self.state = State(state.positions.clone(), state.velocity.clone(),
            history=_copy_history(state.history),
            candidate=state.candidate.clone(), inertial=state.inertial.clone())
        self.control = replace(control,
            body_current=control.body_current.clone(), body_next=control.body_next.clone(),
            pin_targets=None if control.pin_targets is None else control.pin_targets.clone(),
            external_forces=None if control.external_forces is None else control.external_forces.clone())
        self.body = None if state.body_contact is None else replace(state.body_contact, **{
            name: getattr(state.body_contact, name).clone() for name in
            ('collision_points', 'collision_displacement', 'collision_normals')})
        self.energy = copy(solver.energy)
        if isinstance(solver.energy, SewingEnergy):
            e = solver.energy
            self.energy = SewingEnergy(copy(e.base), e.indices, e.ratios, e.stiffness,
                                       e.attachment_ids, e.attachment_stiffness)
            self.energy.targets = None if e.targets is None else e.targets.clone()
        raw = state.collision_snapshot.contacts
        self.names = tuple(CollisionInfo.__dataclass_fields__)
        self.pairs = CollisionInfo(*(torch.empty((2 << max(getattr(raw, name).numel()-1, 0).bit_length(),),
            dtype=torch.int64, device=state.positions.device) for name in self.names))
        self.snapshot = CollisionSnapshot(state.collision_snapshot.reference.clone(), self.pairs)
        self.snapshot_source = None
        # Iteration, host refresh, iteration limit, snapshot changed, VT count, EE count.
        self.status = torch.zeros(6, dtype=torch.int32, device=state.positions.device)
        self.pair_counts = self.status[4:6]
        self.condition = torch.ones(1, dtype=torch.int32, device=state.positions.device)
        self.retry = torch.zeros_like(self.condition)
        self.remaining = torch.zeros_like(self.condition)
        self.no_refresh = torch.zeros_like(self.condition)
        self.no_factors = torch.ones(1, device=state.positions.device)
        self.status_wp, self.condition_wp = wp.from_torch(self.status), wp.from_torch(self.condition)
        self.grid_source = solver.detector.grid_query if solver.refresh_on_budget else None
        self.surface = getattr(solver.detector, "surface_ids", None)
        self.grid = None if self.grid_source is None else copy(self.grid_source)
        self.safe, self.overflow = torch.ones_like(self.condition), torch.zeros_like(self.condition)
        self.safe_wp, self.overflow_wp = wp.from_torch(self.safe), wp.from_torch(self.overflow)
        self.prepare_in_graph = (self.grid is not None and solver.config.reuse_collision_snapshot
                                 and solver.config.collision_detection in {'dynamic', 'pre_init'})
        self.prepare_pending = torch.zeros_like(self.condition)
        self.prepare_pending_wp = wp.from_torch(self.prepare_pending)
        self.last_status = [0] * 6
        self.load(state, control)
        stream = torch.cuda.Stream(device=state.positions.device)
        stream.wait_stream(torch.cuda.current_stream())
        warp_stream = _stream_from_torch(stream)
        with torch.cuda.stream(stream), wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False):
            if self.prepare_in_graph:
                self.query_body()
            for _ in range(3):
                self.snapshot_source = None
                self.load(state, control)
                self.iteration()
            if self.grid is not None:
                self.refresh()
            self.snapshot_source = None
            self.load(state, control)
        torch.cuda.current_stream().wait_stream(stream)
        # Conditional capture changes CUDA capture IDs. Keep all temporary
        # Torch allocations in a pool owned by this graph, including its body.
        self.pool = torch.cuda.MemPool()
        self.graph = torch.cuda.CUDAGraph()
        with (torch.cuda.graph(self.graph, stream=stream), torch.cuda.use_mem_pool(self.pool),
              wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False)):
            wp.capture_begin(stream=warp_stream, external=True)
            try:
                if self.prepare_in_graph:
                    # BVH refit allocates scratch storage, which CUDA disallows inside conditional nodes.
                    self.query_body()
                    wp.capture_if(self.prepare_pending_wp, self.prepare, stream=warp_stream)
                wp.capture_while(self.condition_wp, self.iteration, stream=warp_stream)
            finally:
                wp.capture_end(stream=warp_stream)
        self.snapshot_source = None

    def fits(self, snapshot):
        return ((self.grid is None or self.grid_source is self.solver.detector.grid_query)
                and all(getattr(snapshot.contacts, name).numel() <= getattr(self.pairs, name).numel()
                        for name in self.names))

    def load_snapshot(self, snapshot):
        if snapshot is self.snapshot_source:
            return
        self.snapshot.reference.copy_(snapshot.reference)
        for name in self.names:
            target, source = getattr(self.pairs, name), getattr(snapshot.contacts, name)
            target[:len(source)].copy_(source)
        self.status[4].fill_(len(snapshot.contacts.vertex_ids))
        self.status[5].fill_(len(snapshot.contacts.first_edge_ids))
        self.snapshot_source = snapshot

    def load(self, state, control, *, prepare=False):
        targets = [self.state.positions, self.state.velocity,
                   self.state.history.last_gradient, self.state.history.last_update, self.state.history.log_scale]
        sources = [state.positions, state.velocity,
                   state.history.last_gradient, state.history.last_update, state.history.log_scale]
        if self.state.history.older is not None:
            targets.append(self.state.history.older)
            sources.append(state.history.older)
        if not prepare:
            targets.extend((self.state.candidate, self.state.inertial))
            sources.extend((state.candidate, state.inertial))
        if self.body is not None and not prepare:
            for name in ('collision_points', 'collision_displacement', 'collision_normals'):
                targets.append(getattr(self.body, name))
                sources.append(getattr(state.body_contact, name))
        for name in ('body_current', 'body_next', 'pin_targets', 'external_forces'):
            if getattr(control, name) is not None:
                targets.append(getattr(self.control, name))
                sources.append(getattr(control, name))
        if isinstance(self.energy, SewingEnergy) and self.energy.targets is not None:
            targets.append(self.energy.targets)
            sources.append(self.solver.energy.targets)
        torch._foreach_copy_(targets, sources)
        self.status[0].fill_(state.iteration)
        self.status[3].zero_()
        self.prepare_pending.fill_(prepare)
        self.load_snapshot(state.collision_snapshot)

    def query_body(self):
        if self.solver.body_query is not None:
            self.body = self.solver.body_query.query(self.state.positions, self.control.body_next,
                                                     self.control.body_current)

    def prepare(self):
        s, solver, control = self.state, self.solver, self.control
        s.inertial.copy_(solver.constrain(s.positions + solver.model.config.timestep * s.velocity, control))
        self.overflow.zero_()
        s.candidate.copy_(s.positions)
        self.remaining.fill_(solver.predictor_attempts)
        self.predict()
        if solver.predictor_attempts > 1:
            wp.capture_while(wp.from_torch(self.retry), self.predict)
        self.status[1].copy_(self.overflow[0])
        self.condition.copy_(1 - self.overflow)
        self.prepare_pending.zero_()

    def predict(self):
        s = self.state
        projection = self.solver.dat.project(self.snapshot, s.inertial, s.candidate, pair_counts=self.pair_counts)
        s.candidate.copy_(projection.positions)
        wp.capture_if(wp.from_torch(projection.needs_refresh), self.refresh)
        self.remaining.sub_(1)
        self.retry.copy_(projection.needs_refresh & (self.remaining > 0) & (self.overflow == 0))

    def project_fixed(self, target, current):
        """Rebuild planes from accepted positions, keeping the last grid reference."""
        dat = self.solver.dat
        result = dat.project(self.snapshot, target, current, pair_counts=self.pair_counts)
        if self.plane_attempts == 1:
            return result
        self.remaining.fill_(self.plane_attempts - 1)

        def check(before, after):
            progress = (after - before).abs().amax()
            residual = (target - after).abs().amax()
            self.retry.copy_((self.remaining > 0) & (progress > 1e-8) & (residual > 1e-8))

        def retry():
            previous = result.positions
            extra = dat.project(self.snapshot, target, previous, pair_counts=self.pair_counts)
            self.remaining.sub_(1)
            check(previous, extra.positions)
            # Each later projection acts on the remaining share of the same target.
            result.scales.add_((1 - result.scales) * extra.scales)
            previous.copy_(extra.positions)

        check(current, result.positions)
        wp.capture_while(wp.from_torch(self.retry), retry)
        return result

    def iteration(self, *, fixed=False):
        s, control, solver = self.state, self.control, self.solver
        candidate = solver.constrain(s.candidate, control)
        body = self.body
        window = solver.config.body_window()
        if window > 1 and body is not None:
            # The surface point moves linearly within the step, so no new body query is needed.
            points, displacement = torch.empty_like(body.collision_points), torch.empty_like(body.collision_displacement)
            wp.launch(_interpolate_body, points.numel() // 3, inputs=[
                wp.from_torch(body.collision_points.reshape(-1, 3), dtype=wp.vec3),
                wp.from_torch(body.collision_displacement.reshape(-1, 3), dtype=wp.vec3), self.status_wp, window,
                wp.from_torch(points.reshape(-1, 3), dtype=wp.vec3), wp.from_torch(displacement.reshape(-1, 3), dtype=wp.vec3)])
            body = replace(body, collision_points=points, collision_displacement=displacement)
        gradient = self.energy.gradient(candidate, s.inertial, s.positions, body,
            cloth_pairs=self.pairs, pair_counts=self.pair_counts,
            external_forces=control.external_forces, **self.parameters)
        inputs = dict(gradient=gradient[None], history=s.history,
                      pinned=solver.model.pinned, graph=solver.graph)
        if solver.network.state_features is not None:
            inputs["state_features"] = cloth_state_inputs(solver.model, candidate, s.positions)[None]
        if getattr(solver.network, "needs_positions", False):
            inputs["positions"] = candidate[None]
        if getattr(solver.network, "needs_frames", False):
            inputs["frames"] = local_frames(candidate, solver.graph)[None]
        update, history = solver.network(**inputs) if solver.object_ids is None else solver._object_update(inputs)
        # The network shifted the previous accepted pair. _accept writes the new
        # pair only after pins and DAT have been applied to this proposal.
        if s.history.older is not None:
            s.history.older.copy_(history.older)
        proposal = solver.constrain(candidate + update[0], control)
        refresh = self.no_refresh
        factors, floor = self.no_factors, 0.0
        if solver.dat is not None:
            projection = (self.project_fixed(proposal, candidate) if fixed else
                          solver.dat.project(self.snapshot, proposal, candidate, pair_counts=self.pair_counts))
            proposal, refresh = projection.positions, projection.needs_refresh
            if solver.config.truncated_scale:
                factors, floor = projection.scales, TRUNCATED_SCALE_FLOOR
        arrays = [wp.from_torch(t.reshape(-1, 3), dtype=wp.vec3) for t in (
            candidate, proposal, history.last_gradient.contiguous(), history.log_scale.contiguous(), s.candidate,
            s.history.last_gradient, s.history.last_update, s.history.log_scale)]
        wp.launch(_accept, len(candidate), inputs=[*arrays, self.status_wp, self.condition_wp,
            wp.from_torch(self.no_refresh if self.grid is not None else refresh), solver.refresh_on_budget,
            wp.from_torch(factors), floor])
        if self.grid is not None and not fixed:
            wp.capture_if(wp.from_torch(refresh), self.refresh)

    def refresh(self):
        candidate = self.state.candidate
        self.grid.positions.copy_(candidate if self.surface is None else candidate[self.surface])
        self.grid.calculate()
        wp.launch(_check_capacity, 1, inputs=[wp.from_torch(self.grid.summary),
            len(self.pairs.vertex_ids), len(self.pairs.first_edge_ids), *self.grid.capacities,
            self.safe_wp, self.overflow_wp, self.status_wp, self.condition_wp])
        wp.capture_if(self.safe_wp, self.pack_snapshot)

    def pack_snapshot(self):
        self.snapshot.reference.copy_(self.state.candidate)
        for i, (sources, targets) in enumerate(((self.pairs.vertex_ids, self.pairs.face_ids),
                                                (self.pairs.first_edge_ids, self.pairs.second_edge_ids))):
            cached, counts = self.grid.buffers[i]
            pack[(triton.cdiv(counts.numel(), 4),)](
                self.grid.kept[i], cached, self.grid.offsets[i], sources, targets,
                counts.numel(), cached.shape[1], 4, 32, num_warps=4)

        if self.surface is not None:
            vertices = self.pairs.vertex_ids
            wp.launch(_full_vertices, len(vertices), inputs=[
                wp.from_torch(vertices), wp.from_torch(self.surface), wp.from_torch(self.pair_counts)])

    def run(self, limit):
        self.status[2].fill_(limit)
        self.condition.fill_(1)
        self.graph.replay()
        self.last_status = self.status.tolist()
        return self.last_status[:2]

    def store(self, state):
        state.candidate = self.state.candidate.clone()
        state.inertial = self.state.inertial.clone()
        state.body_contact = self.body
        state.history = _copy_history(self.state.history)
        if self.grid is not None and self.last_status[3] and not self.last_status[1]:
            sizes = [self.last_status[4]] * 2 + [self.last_status[5]] * 2
            # Allocate by capacity so successive snapshots reuse the allocator's blocks; copy only the used rows.
            pairs = [torch.empty_like(getattr(self.pairs, name))[:size] for name, size in zip(self.names, sizes)]
            torch._foreach_copy_(pairs, [getattr(self.pairs, name)[:size] for name, size in zip(self.names, sizes)])
            state.collision_snapshot = CollisionSnapshot(self.snapshot.reference.clone(), CollisionInfo(*pairs))
            self.snapshot_source = state.collision_snapshot
