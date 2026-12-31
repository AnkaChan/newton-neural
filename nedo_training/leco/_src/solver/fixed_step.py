"""Record one fixed-schedule deformable step in a caller-owned CUDA graph."""

from copy import copy
from dataclasses import fields

import torch
import warp as wp

from ..geometry.collision_kernels import _stream_from_torch
from ..sim.contacts import CollisionInfo
from ..sim.state import CollisionSnapshot, State
from .iteration_graph import IterationGraph


def _copy_into(target, source):
    for field in fields(source):
        value = getattr(source, field.name)
        if value is not None:
            getattr(target, field.name).copy_(value)


class FixedStep:
    """Warm up once. Record with torch.cuda.graph, then edit controls in place before each replay.

    Read frame and overflow on the device. An overflow leaves the last accepted state
    intact and blocks further commits until reset. Rebuild with larger capacities
    before retrying. Keep this object alive for the lifetime of the graph.
    """

    @torch.no_grad()
    def __init__(
        self,
        solver,
        initial,
        control,
        *,
        detections=1,
        plane_attempts=1,
        pair_capacity=None,
        body_stiffness=None,
        cloth_stiffness=None,
    ):
        cfg = solver.config
        if (
            solver.network.training
            or not cfg.dat
            or cfg.dat_mode != "incremental"
            or cfg.collision_broad_phase != "hash_grid"
        ):
            raise ValueError("fixed steps require inference, incremental DAT and hash_grid")
        if cfg.collision_rest_exclusion_radius:
            raise ValueError("fixed steps require a grid with no rest exclusion")
        if detections not in (1, 2, 4) or detections > cfg.iterations:
            raise ValueError("choose 1, 2 or 4 detections up to the number of iterations")
        if type(plane_attempts) is not int or not 1 <= plane_attempts <= 8:
            raise ValueError("choose 1 to 8 plane attempts")
        if pair_capacity is not None and (len(pair_capacity) != 2 or any(c < 1 for c in pair_capacity)):
            raise ValueError("set positive VT and EE capacities")
        self.solver = solver
        self.control = control
        self.detections = detections
        self.state = State(
            initial.positions.clone(), initial.velocity.clone(), solver.initial_history(initial.positions)
        )
        seed = copy(self.state)
        solver.prepare(seed, control)
        self.work = IterationGraph(
            solver, seed, control, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness
        )
        g = self.work
        g.plane_attempts = plane_attempts
        if g.grid is None:
            raise ValueError("no CUDA grid available")
        if pair_capacity is not None:
            g.pairs = CollisionInfo(*(g.pairs.vertex_ids.new_empty(size) for c in pair_capacity for size in (c, c)))
            g.snapshot = CollisionSnapshot(g.snapshot.reference, g.pairs)
        self.frame = torch.zeros_like(g.condition)
        self.overflow = torch.zeros_like(g.condition)
        self.reset(initial)

    @torch.no_grad()
    def reset(self, initial):
        self.state.positions.copy_(initial.positions)
        self.state.velocity.copy_(initial.velocity)
        _copy_into(self.state.history, initial.history or self.solver.initial_history(initial.positions))
        self.frame.fill_(initial.frame)
        self.overflow.zero_()

    def _predict(self):
        g = self.work
        state = g.state
        # Keep the captured destination alive even if the initializer replaces a field.
        scale = state.history.log_scale
        target = self.solver.initial_candidate(state, state.inertial, g.control)
        if state.history.log_scale is not scale:
            scale.copy_(state.history.log_scale)
            state.history.log_scale = scale
        proposal = g.project_fixed(target, state.positions)
        state.candidate.copy_(self.solver.constrain(proposal.positions, g.control))

    def _iterate(self):
        self.work.iteration(fixed=True)

    def _commit(self):
        s = self.work.state
        self.state.velocity.copy_((s.candidate - s.positions) / self.solver.model.config.timestep)
        self.state.positions.copy_(s.candidate)
        _copy_into(self.state.history, s.history)
        self.frame.add_(1)

    @torch.no_grad()
    def record(self):
        """Record all queries, projections, K updates and the guarded state write."""
        g = self.work
        s = g.state
        stream = _stream_from_torch(torch.cuda.current_stream(s.positions.device))
        with torch.cuda.use_mem_pool(g.pool), wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            wp.capture_begin(stream=stream, external=True)
            try:
                _copy_into(g.control, self.control)
                s.positions.copy_(self.state.positions)
                s.velocity.copy_(self.state.velocity)
                _copy_into(s.history, self.state.history)
                g.query_body()
                s.inertial.copy_(
                    self.solver.constrain(s.positions + self.solver.model.config.timestep * s.velocity, g.control)
                )
                s.candidate.copy_(s.positions)
                g.status.zero_()
                for i in range(self.detections):
                    g.refresh()
                    self.overflow.bitwise_or_(g.overflow)
                    if i == 0 and self.solver.has_pins:
                        pins = self.solver.pin_indices
                        travel = (g.control.pin_targets - s.positions[pins]).norm(dim=-1)
                        self.overflow.bitwise_or_((travel > self.solver.dat.radius).any().int())
                    g.condition.copy_(1 - self.overflow)
                    if i == 0:
                        wp.capture_if(g.condition_wp, self._predict)
                    g.status[2].fill_((i + 1) * self.solver.config.iterations // self.detections)
                    wp.capture_while(g.condition_wp, self._iterate)
                g.safe.copy_(1 - self.overflow)
                wp.capture_if(g.safe_wp, self._commit)
            finally:
                wp.capture_end(stream=stream)
