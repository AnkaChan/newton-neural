# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""MJWarp binding for NeDO. Replace the direction of the acceleration solve and keep coupled native rows."""

import contextlib

import newton
import torch
import warp as wp
from newton.solvers import SolverBase, SolverMuJoCo

from ..core.graph import GraphedWork
from ..nedo.reduced import NeDOReduced

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _objective_value_gradient(
    sparse: bool,
    ne: wp.array[int],
    nf: wp.array[int],
    nefc: wp.array[int],
    rownnz: wp.array2d[int],
    rowadr: wp.array2d[int],
    colind: wp.array3d[int],
    jac: wp.array3d[float],
    diagonal: wp.array2d[float],
    aref: wp.array2d[float],
    friction: wp.array2d[float],
    mass_rowadr: wp.array[int],
    mass_col: wp.array[int],
    mass_adr: wp.array[int],
    mass: wp.array2d[float],
    acceleration: wp.array2d[float],
    ma: wp.array2d[float],
    smooth: wp.array2d[float],
    constraint: wp.array2d[float],
    row_force: wp.array2d[float],
    elliptic: bool,
    gradient: wp.array2d[float],
    cost: wp.array[wp.float64],
):
    world, lane = wp.tid()
    energy = wp.float64(0.0)
    for dof in range(lane, acceleration.shape[1], wp.block_dim()):
        gradient[world, dof] = ma[world, dof] - smooth[world, dof] - constraint[world, dof]
        product = wp.float64(0.0)
        for k in range(mass_rowadr[dof], mass_rowadr[dof + 1]):
            product += wp.float64(mass[world, mass_adr[k]]) * wp.float64(acceleration[world, mass_col[k]])
        a = wp.float64(acceleration[world, dof])
        energy += wp.float64(0.5) * a * product - a * wp.float64(smooth[world, dof])
    for row in range(lane, wp.min(nefc[world], diagonal.shape[1]), wp.block_dim()):
        r = -wp.float64(aref[world, row])
        if sparse:
            for k in range(rowadr[world, row], rowadr[world, row] + rownnz[world, row]):
                r += wp.float64(jac[world, 0, k]) * wp.float64(acceleration[world, colind[world, 0, k]])
        else:
            for dof in range(acceleration.shape[1]):
                r += wp.float64(jac[world, row, dof]) * wp.float64(acceleration[world, dof])
        weight = wp.float64(diagonal[world, row])
        value = wp.float64(0.5) * weight * r * r
        if elliptic and weight > wp.float64(0.0):
            # For a coupled cone use the dual value at MJWarp's minimizing row forces.
            force = wp.float64(row_force[world, row])
            value = -force * (r + wp.float64(0.5) * force / weight)
        elif row >= ne[world] and row < ne[world] + nf[world]:
            f = wp.float64(friction[world, row])
            if wp.abs(weight * r) > f:
                value = f * (wp.abs(r) - wp.float64(0.5) * f / weight)
        elif row >= ne[world] + nf[world] and r >= wp.float64(0.0):
            value = wp.float64(0.0)
        energy += value
    total = wp.tile_reduce(wp.add, wp.tile(energy, preserve_type=True))[0]
    if lane == 0:
        cost[world] = total


class SolverNeDOReduced(SolverBase):
    """Solve the MJWarp acceleration objective with one reduced optimizer per moving tree.

    Pass an explicit trained optimizer. Fresh direction heads give zero displacement.
    Uses CUDA, implicitfast and pyramidal rows. All trees share the physical warm start, constraint evaluation
    and the step size selected for their world. By default the solver applies the full predicted step.
    It uses private Newton and MJWarp interfaces. The caller can capture the
    step after warm-up. No numerical fallback runs during deployment.

    Args:
        model: Rigid Newton model with identical joint layouts across worlds.
        optimizer: Ordered collection of per-tree optimizers.
        neural_iterations: Fixed number of learned directions per substep.
        line_search: Run one native line search per world for each learned direction.
        inference_factory: Optional factory for fused direct updates. Called with the solver and bound
            optimizer on the Warp stream. The returned object implements initialize(qpos) and step(solver).
        use_cuda_graph: Cache the learned iterations after warm-up. External capture also works when disabled.
        **kwargs: Options for Newton's SolverMuJoCo.
    """

    use_mujoco_cpu = False
    ObservableKind = SolverMuJoCo.ObservableKind
    Observables = SolverMuJoCo.Observables
    SUPPORTED_OBSERVABLES = SolverMuJoCo.SUPPORTED_OBSERVABLES

    @classmethod
    def register_custom_attributes(cls, builder):
        """Register the MuJoCo attributes consumed by the physics backend."""
        SolverMuJoCo.register_custom_attributes(builder)

    def __init__(
        self,
        model: newton.Model,
        *,
        optimizer: NeDOReduced,
        neural_iterations: int = 10,
        line_search: bool = False,
        inference_factory=None,
        use_cuda_graph: bool = True,
        **kwargs,
    ) -> None:
        from mujoco_warp._src import forward, smooth, solver, types

        if not isinstance(optimizer, NeDOReduced):
            raise TypeError("Pass NeDOReduced with one NeuralReducedOptimizer per tree")
        if model.particle_count or not model.device.is_cuda:
            raise ValueError("SolverNeDOReduced requires rigid bodies on CUDA")
        if neural_iterations < 1:
            raise ValueError("neural_iterations must be positive")
        if line_search and inference_factory is not None:
            raise ValueError("Frozen inference requires direct updates")
        kwargs.setdefault("integrator", "implicitfast")
        kwargs.setdefault("cone", "pyramidal")
        kwargs.setdefault("solver", "newton")
        kwargs.setdefault("use_mujoco_contacts", False)
        super().__init__(model)
        self._backend = SolverMuJoCo(model, **kwargs)
        if self._backend.use_mujoco_cpu or self._backend._use_speculative_contacts:
            raise ValueError("Reduced NeDO requires ordinary MJWarp contacts")
        self.mj_model = self._backend.mj_model
        self.mjw_model = self._backend.mjw_model
        self.mjw_data = self._backend.mjw_data
        m, d = self.mjw_model, self.mjw_data
        if (
            m.opt.integrator != types.IntegratorType.IMPLICITFAST
            or m.opt.cone != types.ConeType.PYRAMIDAL
            or m.opt.solver != types.SolverType.NEWTON
        ):
            raise ValueError("Reduced NeDO requires implicitfast, pyramidal friction and Newton rows")
        if m.opt.enableflags or m.opt.noslip_iterations or m.nsensor or m.callback.control:
            raise ValueError("Enabled optional flags, sensors, callbacks and noslip are unsupported")
        # Newton owns contact conversion, state import/export and observables. Its
        # private MJWarp step is the only integration hook on this backend instance.
        if not hasattr(self._backend, "_mujoco_warp_step"):
            raise RuntimeError("Newton does not expose the MJWarp step required by reduced NeDO")
        self._backend._mujoco_warp_step = self._mujoco_warp_step
        self.line_search = line_search
        self.neural_iterations = neural_iterations
        self.use_cuda_graph = use_cuda_graph
        self._work = GraphedWork(self._solve, self.device, use_cuda_graph=use_cuda_graph)
        self.optimizer = optimizer
        self._experiment = None
        self._native = solver
        self._forward = forward
        self._smooth = smooth
        self._gradient = wp.empty_like(d.qacc)
        self._cost = wp.empty(d.nworld, dtype=wp.float64, device=self.device)
        self.last_residual = wp.to_torch(self._gradient)
        self.last_cost = wp.to_torch(self._cost)
        self._acceleration = wp.to_torch(d.qacc)
        self.rejections = self._acceleration.new_zeros(d.nworld, dtype=torch.long)
        warm = not (m.opt.disableflags & types.DisableBit.WARMSTART)
        with wp.ScopedDevice(self.device), self._torch_on_warp_stream():
            if hasattr(solver, "create_solver_context"):
                self._context = solver.create_solver_context(m, d)
                self._init_dof = solver._solve_init_dof(warm, m.is_sparse, not smooth.skip_qacc_smooth(m, d))
            else:
                # The branch's locked MJWarp 3.17 always computes the smooth acceleration.
                self._context = solver._create_solver_context(m, d)
                self._init_dof = solver._solve_init_dof(warm, m.is_sparse)
            optimizer.bind(self)
            with torch.no_grad():
                self._inference = inference_factory(self, optimizer) if inference_factory is not None else None

    @contextlib.contextmanager
    def _torch_on_warp_stream(self):
        warp_stream = wp.get_stream(self.device)
        caller = torch.cuda.current_stream(wp.device_to_torch(self.device))
        stream = wp.stream_to_torch(warp_stream)
        fence = not warp_stream.is_capturing and caller.cuda_stream != warp_stream.cuda_stream
        if fence:
            stream.wait_stream(caller)
        try:
            with torch.cuda.stream(stream):
                yield
        finally:
            if fence:
                caller.wait_stream(stream)

    def observables(self, kinds, *, contacts=None, requires_grad=None):
        """Allocate outputs on the backend that populates them during step."""
        return self._backend.observables(kinds, contacts=contacts, requires_grad=requires_grad)

    def notify_model_changed(self, flags):
        """Synchronize model edits with MJWarp."""
        self._backend.notify_model_changed(flags)

    def update_contacts(self, contacts, state=None):
        """Export contact forces from the latest solve."""
        self._backend.update_contacts(contacts, state)

    def get_max_contact_count(self):
        """Return the size required for contact storage."""
        return self._backend.get_max_contact_count()

    def step(self, state_in, state_out, control, contacts, dt, *, observables=None):
        with torch.no_grad(), self._torch_on_warp_stream():
            self._backend.step(state_in, state_out, control, contacts, dt, observables=observables)

    def reset(self, state, world_mask=None, flags=None):
        with torch.no_grad(), self._torch_on_warp_stream():
            self._backend.reset(state, world_mask, flags)
            self.optimizer.reset(world_mask)

    def _mujoco_warp_step(self):
        m, d = self.mjw_model, self.mjw_data
        self._forward.fwd_position(m, d, factorize=False)
        self._forward.fwd_velocity(m, d)
        self._forward.fwd_actuation(m, d)
        self._forward.fwd_acceleration(m, d, factorize=True)
        if self._experiment is None:
            self._work.run()
        else:
            self._experiment(self)
        if m.opt.run_rne_postconstraint:
            self._smooth.rne_postconstraint(m, d)
        self._forward.implicit(m, d)

    def _refresh_constraints(self):
        """Refresh Ma and the native constraint forces at the current acceleration."""
        m, d, ctx = self.mjw_model, self.mjw_data, self._context
        # Reuse the skip mask on MJWarp 4. The older runtime only exposes the combined initializer.
        if hasattr(self._native, "_mul_jac_vec"):
            self._native._mul_jac_vec(m, d, ctx, d.qacc, ctx.Jaref, ctx.done, subtract_aref=True)
            self._native._mul_m_compact_aware(m, d, ctx, d.efc.Ma, d.qacc, ctx.done)
            self._native._update_constraint(m, d, ctx)
        else:
            self._native.init_context(m, d, ctx, grad=False)

    def _objective(self):
        self._refresh_constraints()
        m, d = self.mjw_model, self.mjw_data
        wp.launch(
            _objective_value_gradient,
            dim=(d.nworld, 128),
            block_dim=128,
            inputs=[
                m.is_sparse,
                d.ne,
                d.nf,
                d.nefc,
                d.efc.J_rownnz,
                d.efc.J_rowadr,
                d.efc.J_colind,
                d.efc.J,
                d.efc.D,
                d.efc.aref,
                d.efc.frictionloss,
                m.M_mulm_rowadr,
                m.M_mulm_col,
                m.M_mulm_madr,
                d.M,
                d.qacc,
                d.efc.Ma,
                d.qfrc_smooth,
                d.qfrc_constraint,
                d.efc.force,
                getattr(self, "recorded_elliptic", False),
                self._gradient,
                self._cost,
            ],
            device=self.device,
        )
        return self.last_residual, self.last_cost

    def _start(self, optimizer):
        d = self.mjw_data
        wp.launch(
            self._init_dof,
            dim=self._acceleration.shape,
            inputs=[d.nefc, d.qacc_warmstart, d.qacc_smooth],
            outputs=[d.qacc, d.qfrc_constraint],
            device=self.device,
        )
        if hasattr(self._native, "launch_inertia_scale"):
            self._context.done.zero_()
            self._native.launch_inertia_scale(self.mjw_model, d.M, self._context.inertia_scale, d)
        optimizer.initialize(wp.to_torch(d.qpos))

    def _search(self, p):
        ctx = self._context
        # A learned direction may change even if the native active set did not.
        ctx.search_unchanged.zero_()
        wp.to_torch(ctx.search).copy_(p)
        wp.to_torch(ctx.search_dot).copy_(p.square().sum(-1))
        wp.to_torch(ctx.done).copy_(~p.any(dim=1))
        ctx.alpha.zero_()
        self._native._linesearch(self.mjw_model, self.mjw_data, ctx)
        ctx.done.zero_()
        return wp.to_torch(ctx.alpha)

    def _solve(self):
        frozen = self._inference
        if frozen is not None:
            self._start(frozen)
            for _ in range(self.neural_iterations):
                frozen.step(self)
            # Fused steps refresh forces internally. Only the final state needs a scalar cost.
            self._objective()
        else:
            self._start(self.optimizer)
            dt2 = self._displacement_factor(self.optimizer)
            self._objective()
            for _ in range(self.neural_iterations):
                self._advance(self.optimizer, self.rejections, dt2)
        self.mjw_data.solver_niter.fill_(self.neural_iterations)

    def _displacement_factor(self, optimizer):
        if optimizer.acceleration_scale:
            return None
        return wp.to_torch(self.mjw_model.opt.timestep).reshape(-1, 1).square()

    def _advance(self, optimizer, rejections, dt2):
        # A search evaluates a trial before committing history and overwrites the residual buffer.
        direction, logs = optimizer(self.last_residual.clone() if self.line_search else self.last_residual)
        self._apply(optimizer, rejections, dt2, direction, logs)

    def _apply(self, optimizer, rejections, dt2, direction, logs):
        before = self._acceleration.clone()
        scale = logs.exp().index_select(1, optimizer.scale_groups)
        step = direction * scale
        if dt2 is not None:
            step = step / dt2
        if not self.line_search:
            self._acceleration.add_(step)
            self._commit_direct(optimizer, dt2, before, scale, logs)
            self._objective()
            return

        old_cost = self.last_cost.clone()
        bad = ~torch.isfinite(step.square().sum(-1)) | (scale <= 0).any(-1)
        alpha = self._search(step.masked_fill(bad[:, None], 0.0))
        _, cost = self._objective()
        reject = bad | (cost > old_cost) | ~torch.isfinite(cost) | ~torch.isfinite(alpha)
        a = self._acceleration
        a.copy_(torch.where(reject[:, None], before, a))
        rejections.add_(reject)
        applied = a - before
        optimizer.commit((applied if dt2 is None else applied * dt2) / scale, logs, reject)
        # Restore reactions and row states after rollback, before integration or another proposal.
        self._objective()

    def _commit_direct(self, optimizer, dt2, before, scale, logs):
        # Record the realized change, including rounding in acceleration coordinates.
        applied = self._acceleration - before
        optimizer.commit_direct((applied if dt2 is None else applied * dt2) / scale, logs)
