# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared MuJoCo constraint physics for the two AlphaNIST NeIO replays.

Composition root: SolverNeIOMuJoCo. Newton's MuJoCo solver owns push/pull, collision
conversion, model notifications and observables. MJWarp owns dynamics, constraints
and implicitfast integration. The selected optimizer owns its weights and history.
This module owns only the acceleration/body-update coordinate map and solve loop.
No global monkeypatching, copied contact laws or numerical fallback in neural mode.
Experimental module: this integration may change without deprecation. It requires
the MJWarp private API in the pinned Alpha NIST study environment. Only rigid,
homogeneous worlds, implicitfast integration and pyramidal friction are covered.
"""

import contextlib

import newton
import numpy as np
import torch
import warp as wp
from mujoco_warp._src import forward, smooth, solver, support, types

from newton_neural._src.core.graph import GraphedWork
from newton_neural._src.neio.optimizer import NeIOStateData
from newton_neural._src.neio.rigid import quat_rotate
from newton_neural.models import Precision
from newton_neural.neio import NeIORigid

__all__ = ["SolverNeIOMuJoCo"]

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _body_jacobian(
    body_ids: wp.array[int],
    parent: wp.array[int],
    root: wp.array[int],
    dof_body: wp.array[int],
    ancestor: wp.array2d[int],
    subtree_com: wp.array2d[wp.vec3],
    cdof: wp.array2d[wp.spatial_vector],
    xipos: wp.array2d[wp.vec3],
    result: wp.array3d[float],
):
    world, local_body, dof = wp.tid()
    body = body_ids[local_body]
    linear, angular = support.jac_dof(
        parent, root, dof_body, ancestor, subtree_com, cdof, xipos[world, body], body, dof, world
    )
    for axis in range(3):
        result[world, 6 * local_body + axis, dof] = linear[axis]
        result[world, 6 * local_body + 3 + axis, dof] = angular[axis]


@wp.kernel
def _extract_equalities(
    sparse: bool,
    ne: wp.array[int],
    rownnz: wp.array2d[int],
    rowadr: wp.array2d[int],
    colind: wp.array3d[int],
    source: wp.array3d[float],
    target: wp.array3d[float],
):
    world, row = wp.tid()
    for dof in range(target.shape[2]):
        target[world, row, dof] = 0.0
    if row >= ne[world]:
        return
    if sparse:
        for k in range(rowadr[world, row], rowadr[world, row] + rownnz[world, row]):
            target[world, row, colind[world, 0, k]] = source[world, 0, k]
    else:
        for dof in range(target.shape[2]):
            target[world, row, dof] = source[world, row, dof]


@wp.kernel
def _scatter_wrench(
    indices: wp.array2d[int], values: wp.array3d[float], forces: wp.array[wp.vec3], torques: wp.array[wp.vec3]
):
    world, local_body = wp.tid()
    body = indices[world, local_body]
    forces[body] = -wp.vec3(values[world, local_body, 0], values[world, local_body, 1], values[world, local_body, 2])
    torques[body] = -wp.vec3(values[world, local_body, 3], values[world, local_body, 4], values[world, local_body, 5])


@wp.kernel
def _gather_motion(indices: wp.array2d[int], proposed: wp.array2d[float], latent: wp.array3d[float]):
    world, local_body, axis = wp.tid()
    value = proposed[indices[world, local_body], axis]
    latent[world, local_body, axis] = wp.where(wp.isfinite(value), value, 0.0)


@wp.kernel
def _select_best(
    cost: wp.array[wp.float64],
    acceleration: wp.array2d[float],
    best_cost: wp.array[wp.float64],
    best: wp.array2d[float],
    rejected: wp.array[bool],
    restore: bool,
):
    world = wp.tid()
    value, previous = cost[world], best_cost[world]
    improve = wp.isfinite(value) and value < previous
    rejected[world] = not wp.isfinite(value) or (not improve and value > previous)
    if improve:
        best_cost[world] = value
        for dof in range(acceleration.shape[1]):
            best[world, dof] = acceleration[world, dof]
    elif restore:
        for dof in range(acceleration.shape[1]):
            acceleration[world, dof] = best[world, dof]


@wp.kernel
def _scale_direction(motion: wp.array2d[float], timestep: wp.array[float], direction: wp.array2d[float]):
    world, dof = wp.tid()
    dt = timestep[world % timestep.shape[0]]
    direction[world, dof] = motion[world, dof] / (dt * dt)


@wp.kernel(module="unique", module_options={"enable_backward": False, "fuse_fp": False})
def _apply_update(
    indices: wp.array2d[int],
    motion: wp.array2d[float],
    latent: wp.array3d[float],
    alpha: wp.array[float],
    timestep: wp.array[float],
    acceleration: wp.array2d[float],
    applied: wp.array2d[float],
):
    world, axis = wp.tid()
    step = alpha[world]
    if axis < acceleration.shape[1]:
        dt = timestep[world % timestep.shape[0]]
        # Preserve the separate FP32 multiply, divide and add of the tensor implementation.
        acceleration[world, axis] += (motion[world, axis] * step) / (dt * dt)
    if axis < indices.shape[1] * 6:
        body, component = axis // 6, axis % 6
        applied[indices[world, body], component] = latent[world, body, component] * step


@wp.kernel
def _set_pose(
    indices: wp.array2d[int],
    bodies: wp.array[int],
    xpos: wp.array2d[wp.vec3],
    xquat: wp.array2d[wp.quat],
    result: wp.array[wp.transform],
):
    world, local_body = wp.tid()
    body = bodies[local_body]
    quat = xquat[world, body]  # MJWarp quaternion storage is wxyz.
    result[indices[world, local_body]] = wp.transform(xpos[world, body], wp.quat(quat[1], quat[2], quat[3], quat[0]))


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
        if row >= ne[world] and row < ne[world] + nf[world]:
            f = wp.float64(friction[world, row])
            if wp.abs(weight * r) > f:
                value = f * (wp.abs(r) - wp.float64(0.5) * f / weight)
        elif row >= ne[world] + nf[world] and r >= wp.float64(0.0):
            value = wp.float64(0.0)
        energy += value
    total = wp.tile_reduce(wp.add, wp.tile(energy, preserve_type=True))[0]
    if lane == 0:
        cost[world] = total


@wp.func
def _row_derivative(r: wp.float64, diagonal: wp.float64, friction: wp.float64, kind: int):
    value = diagonal * r
    if kind == 1:
        value = wp.clamp(value, -friction, friction)
    elif kind == 2:
        value = wp.min(value, wp.float64(0.0))
    return value


@wp.kernel
def _line_search(
    ne: wp.array[int],
    nf: wp.array[int],
    nefc: wp.array[int],
    diagonal: wp.array2d[float],
    friction: wp.array2d[float],
    residual: wp.array2d[float],
    jv: wp.array2d[float],
    gradient: wp.array2d[float],
    direction: wp.array2d[float],
    mv: wp.array2d[float],
    alpha: wp.array[float],
):
    world, lane = wp.tid()
    slope, mass_curve = wp.float64(0.0), wp.float64(0.0)
    for i in range(lane, direction.shape[1], wp.block_dim()):
        slope += wp.float64(gradient[world, i]) * wp.float64(direction[world, i])
        mass_curve += wp.float64(mv[world, i]) * wp.float64(direction[world, i])
    slope = wp.tile_reduce(wp.add, wp.tile(slope, preserve_type=True))[0]
    mass_curve = wp.tile_reduce(wp.add, wp.tile(mass_curve, preserve_type=True))[0]
    if slope >= wp.float64(0.0) or not wp.isfinite(slope):
        if lane == 0:
            alpha[world] = 0.0
        return
    lo, hi, x = wp.float64(0.0), wp.float64(1.0), wp.float64(0.0)
    accepted = wp.float64(0.0)
    for iteration in range(8):
        row_slope, row_curve = wp.float64(0.0), wp.float64(0.0)
        for row in range(lane, wp.min(nefc[world], residual.shape[1]), wp.block_dim()):
            kind = int(2)
            if row < ne[world]:
                kind = 0
            elif row < ne[world] + nf[world]:
                kind = 1
            r, v = wp.float64(residual[world, row]), wp.float64(jv[world, row])
            k, f = wp.float64(diagonal[world, row]), wp.float64(friction[world, row])
            shifted = r + x * v
            row_slope += (_row_derivative(shifted, k, f, kind) - _row_derivative(r, k, f, kind)) * v
            active = kind == 0 or (kind == 1 and wp.abs(k * shifted) < f) or (kind == 2 and shifted < wp.float64(0.0))
            if active:
                row_curve += k * v * v
        deriv = slope + x * mass_curve + wp.tile_reduce(wp.add, wp.tile(row_slope, preserve_type=True))[0]
        curve = mass_curve + wp.tile_reduce(wp.add, wp.tile(row_curve, preserve_type=True))[0]
        if wp.abs(deriv) <= wp.float64(1.0e-6) * wp.abs(slope):
            accepted = x
            break
        if deriv < wp.float64(0.0):
            lo = x
            accepted = x
            if x == wp.float64(1.0):
                break
        else:
            hi = x
        next_x = x - deriv / wp.max(curve, wp.float64(1.0e-30))
        if next_x <= lo or next_x > hi:
            if iteration == 0 and next_x > hi:
                next_x = hi
            else:
                next_x = wp.float64(0.5) * (lo + hi)
        x = next_x
    if lane == 0:
        alpha[world] = float(accepted)


class SolverNeIOMuJoCo(newton.solvers.SolverMuJoCo):
    """Experimental MJWarp constraint objective solved with a selected rigid optimizer.

    The parent owns scene conversion, collision inputs, actuation, state synchronization and observables.
    This class replaces only the acceleration solve. ``oracle=True`` uses the numerical reference instead,
    for controlled comparisons; neural mode never falls back to it. ``neural_iterations`` sets the fixed budget.
    Each step defines a new preconditioned objective, so its optimizer history is cleared by default.
    ``precision`` changes only network inference; physics and history remain float32.
    Private MJWarp solver APIs require the pinned study runtime documented in the README.
    """

    def __init__(
        self,
        model,
        *,
        checkpoint=None,
        optimizer_factory=None,
        neural_iterations=30,
        precision="fp32",
        compile=True,
        oracle=False,
        history_at_step_start="clear",
        **kwargs,
    ):
        if model.particle_count or not model.device.is_cuda:
            raise ValueError("The NeIO MuJoCo study requires rigid bodies on CUDA")
        if neural_iterations < 0:
            raise ValueError("neural_iterations must be nonnegative")
        super().__init__(model, **kwargs)
        m, d = self.mjw_model, self.mjw_data
        if self.use_mujoco_cpu or self._use_speculative_contacts:
            raise ValueError("The objective study requires ordinary MJWarp contacts")
        if m.opt.integrator != types.IntegratorType.IMPLICITFAST or m.opt.cone != types.ConeType.PYRAMIDAL:
            raise ValueError("The objective study covers implicitfast and pyramidal friction")
        if m.opt.enableflags or m.opt.noslip_iterations or m.nsensor or m.callback.control:
            raise ValueError("Energy/sleep flags, sensors, callbacks and noslip need explicit coverage")
        self.oracle = oracle
        self.neural_iterations = neural_iterations
        self.precision = Precision(precision)
        self.compiled = compile
        if oracle:
            return
        self._context = solver.create_inverse_context(m, d)
        self._direction = wp.empty_like(d.qacc)
        self._mass_direction = wp.empty_like(d.qacc)
        self._jac_direction = wp.empty((d.nworld, d.njmax), dtype=float, device=self.device)
        self._alpha = wp.empty(d.nworld, dtype=float, device=self.device)
        mapping = self.mjc_body_to_newton.numpy()
        valid = np.flatnonzero(np.all(mapping >= 0, axis=0)).astype(np.int32)
        indices = mapping[:, valid]
        if len(np.unique(indices)) != model.body_count:
            raise ValueError("Every Newton body must map once into a MuJoCo world")
        self._body_ids_wp = wp.array(valid, dtype=int, device=self.device)
        self._body_indices_wp = wp.array(indices, dtype=int, device=self.device)
        self._body_indices = wp.to_torch(self._body_indices_wp).long()
        rowadr, col, madr = [getattr(m, n).numpy() for n in ("M_mulm_rowadr", "M_mulm_col", "M_mulm_madr")]
        mass_indices = np.zeros((m.nv, m.nv), dtype=np.int64)
        mass_mask = np.zeros((m.nv, m.nv), dtype=bool)
        for row in range(m.nv):
            for k in range(rowadr[row], rowadr[row + 1]):
                mass_indices[row, col[k]] = madr[k]
                mass_mask[row, col[k]] = True
        td = wp.device_to_torch(self.device)
        eq_types = m.eq_type.numpy()
        dimensions = {0: 3, 1: 6, 2: 1}
        if any(int(t) not in dimensions for t in eq_types):
            raise ValueError("This study covers connect/weld/joint equalities")
        self._equality_rows = sum(dimensions[int(t)] for t in eq_types)
        self._equality_index = torch.arange(self._equality_rows, device=td)
        self._eq_jac = wp.empty((d.nworld, self._equality_rows, m.nv), dtype=float, device=self.device)
        self._mass_indices = torch.tensor(mass_indices, device=td)
        self._mass_mask = torch.tensor(mass_mask, device=td)
        self._jac = wp.empty((d.nworld, len(valid) * 6, m.nv), dtype=float, device=self.device)
        ancestors = m.body_isdofancestor.numpy()
        free = np.zeros(model.body_count, dtype=np.float32)
        free[indices.flatten()] = np.tile(np.any(ancestors[valid], axis=1), d.nworld)
        # This mask describes actual generalized freedom, including reference soft welds.
        self.body_inv_mass_effective = wp.array(free, device=self.device)
        self.body_forces = wp.zeros(model.body_count, dtype=wp.vec3, device=self.device)
        self.body_torques = wp.zeros_like(self.body_forces)
        self._poses = wp.clone(model.body_q)
        self._applied = wp.zeros((model.body_count, 6), dtype=float, device=self.device)
        self._latent = wp.empty((*indices.shape, 6), dtype=float, device=self.device)
        self._gradient = wp.empty_like(d.qacc)
        self._cost = wp.empty(d.nworld, dtype=wp.float64, device=self.device)
        self._best = wp.empty_like(d.qacc)
        self._best_cost = wp.empty_like(self._cost)
        # The final element is the optimizer's global-world sentinel; it remains false.
        self._rejected = wp.zeros(d.nworld + 1, dtype=bool, device=self.device)
        if optimizer_factory is None:
            self.rigid_optimizer = NeIORigid(
                checkpoint=checkpoint, scale_by="world", history_at_step_start=history_at_step_start
            )
            self.rigid_optimizer.bind(self)
        else:
            self.rigid_optimizer = optimizer_factory(self)
        self._data = NeIOStateData(
            body_q=wp.to_torch(self._poses),
            body_forces=wp.to_torch(self.body_forces),
            body_torques=wp.to_torch(self.body_torques),
        )
        self.record_iterations = False
        self.iteration_trace = []
        self.last_residual = None
        self.last_cost = None
        self._neural_work = GraphedWork(self._solve_neural, self.device, use_cuda_graph=False)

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

    def step(self, state_in, state_out, control, contacts, dt, *, observables=None):
        with torch.no_grad(), self._torch_on_warp_stream():
            super().step(state_in, state_out, control, contacts, dt, observables=observables)

    def reset(self, state, world_mask=None, flags=None):
        with torch.no_grad(), self._torch_on_warp_stream():
            super().reset(state, world_mask, flags)
            if not self.oracle:
                self.rigid_optimizer.reset(world_mask)

    def _mujoco_warp_step(self):
        m, d = self.mjw_model, self.mjw_data
        # The same stages and order as MJWarp._forward, with a single solve boundary.
        forward.fwd_position(m, d, factorize=False)
        forward.fwd_velocity(m, d)
        forward.fwd_actuation(m, d)
        forward.fwd_acceleration(m, d, factorize=True)
        if self.oracle:
            solver.solve(m, d)
        else:
            self._neural_work.run()
        if m.opt.run_rne_postconstraint:
            smooth.rne_postconstraint(m, d)
        forward.implicit(m, d)

    def _objective(self):
        m, d, ctx = self.mjw_model, self.mjw_data, self._context
        solver._mul_jac_vec(m, d, ctx, d.qacc, ctx.Jaref, ctx.done, subtract_aref=True)
        support.mul_m(m, d, d.efc.Ma, d.qacc)
        solver._update_constraint(m, d, ctx)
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
                self._gradient,
                self._cost,
            ],
            device=self.device,
        )
        return wp.to_torch(self._gradient), wp.to_torch(self._cost)

    @torch.autocast("cuda", enabled=False)
    def _solve_neural(self):
        m, d = self.mjw_model, self.mjw_data
        wp.launch(
            _body_jacobian,
            dim=(d.nworld, len(self._body_ids_wp), m.nv),
            inputs=[
                self._body_ids_wp,
                m.body_parentid,
                m.body_rootid,
                m.dof_bodyid,
                m.body_isdofancestor,
                d.subtree_com,
                d.cdof,
                d.xipos,
                self._jac,
            ],
            device=self.device,
        )
        wp.launch(
            _set_pose,
            dim=self._body_indices_wp.shape,
            inputs=[self._body_indices_wp, self._body_ids_wp, d.xpos, d.xquat, self._poses],
            device=self.device,
        )
        jac = wp.to_torch(self._jac)
        # Inertial projection, including the reference's armature and locked-body inertia in M.
        # The transpose below supplies exactly the derivative through this SAME linear map.
        mass = wp.to_torch(d.M)[:, self._mass_indices].masked_fill(~self._mass_mask, 0.0)
        body_mass = wp.to_torch(self.model.body_mass)[self._body_indices]
        body_inertia = wp.to_torch(self.model.body_inertia)[self._body_indices]
        q = wp.to_torch(self._poses)[self._body_indices, 3:]
        axes = torch.eye(3, device=q.device).expand(*q.shape[:-1], 3, 3)
        rotation = quat_rotate(q.reshape(-1, 4).repeat_interleave(3, 0), axes.reshape(-1, 3))
        rotation = rotation.reshape(*q.shape[:-1], 3, 3).transpose(-1, -2)
        inertia = rotation @ body_inertia @ rotation.transpose(-1, -2)
        blocks = jac.reshape(d.nworld, -1, 6, m.nv)
        weighted = torch.cat(
            (body_mass[..., None, None] * blocks[:, :, :3], inertia @ blocks[:, :, 3:]), dim=2
        ).flatten(1, 2)
        rhs = wp.to_torch(d.qfrc_smooth)
        # Eliminate the known linear bilateral stiffness from the learned problem's conditioning.
        # This changes the coordinates/initial guess, not the full contact objective or its minimizer.
        count = self._equality_rows
        active = self._equality_index[None, :] < wp.to_torch(d.ne)[:, None]
        wp.launch(
            _extract_equalities,
            dim=(d.nworld, count),
            inputs=[m.is_sparse, d.ne, d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind, d.efc.J, self._eq_jac],
            device=self.device,
        )
        eq_j = wp.to_torch(self._eq_jac)
        eq_d = wp.to_torch(d.efc.D)[:, :count].masked_fill(~active, 0.0)
        eq_ref = wp.to_torch(d.efc.aref)[:, :count].masked_fill(~active, 0.0)
        matrix = mass + eq_j.transpose(-1, -2) @ (eq_d[:, :, None] * eq_j)
        rhs = rhs + (eq_j.transpose(-1, -2) @ (eq_d * eq_ref).unsqueeze(-1)).squeeze(-1)
        factor, self.last_factor_status = torch.linalg.cholesky_ex(matrix, check_errors=False)
        right = torch.cat((weighted.transpose(-1, -2), rhs.unsqueeze(-1)), -1)
        intermediate = torch.linalg.solve_triangular(factor, right, upper=False)
        solved = torch.linalg.solve_triangular(factor.transpose(-1, -2), intermediate, upper=True)
        inverse = solved[:, :, :-1]
        bilateral = solved[:, :, -1].contiguous()
        self._context.done.zero_()
        wp.copy(d.qacc, wp.from_torch(bilateral))
        self._objective()
        wp.copy(self._best_cost, self._cost)
        wp.copy(self._best, d.qacc)
        # Compare the usual warm start on the SAME objective, never substitute a numerical solve.
        if not m.opt.disableflags & types.DisableBit.WARMSTART:
            wp.copy(d.qacc, d.qacc_warmstart)
            self._objective()
            wp.launch(
                _select_best,
                dim=d.nworld,
                inputs=[self._cost, d.qacc, self._best_cost, self._best, self._rejected, True],
                device=self.device,
            )
        self.iteration_trace = []
        for iteration in range(self.neural_iterations):
            gradient, cost = self._objective()
            wp.launch(
                _select_best,
                dim=d.nworld,
                inputs=[self._cost, d.qacc, self._best_cost, self._best, self._rejected, False],
                device=self.device,
            )
            wrench = (inverse.transpose(-1, -2) @ gradient.unsqueeze(-1)).reshape(d.nworld, -1, 6)
            wp.launch(
                _scatter_wrench,
                dim=self._body_indices_wp.shape,
                inputs=[self._body_indices_wp, wp.from_torch(wrench.contiguous()), self.body_forces, self.body_torques],
                device=self.device,
            )
            proposed = self.rigid_optimizer.iterate(self._data, iteration == 0)
            wp.launch(
                _gather_motion,
                dim=self._latent.shape,
                inputs=[self._body_indices_wp, wp.from_torch(proposed), self._latent],
                device=self.device,
            )
            latent = wp.to_torch(self._latent)
            dq = (inverse @ latent.flatten(1).unsqueeze(-1)).squeeze(-1)
            if self.record_iterations and iteration in (0, 1, 2, 9, 29, 99):
                self.iteration_trace.append(
                    {
                        "iteration": iteration,
                        "cost": cost.cpu().tolist(),
                        "directional_derivative": (gradient * dq).sum(-1).cpu().tolist(),
                        "step_norm": dq.norm(dim=-1).cpu().tolist(),
                    }
                )
            wp.launch(
                _scale_direction,
                dim=d.qacc.shape,
                inputs=[wp.from_torch(dq), m.opt.timestep, self._direction],
                device=self.device,
            )
            support.mul_m(m, d, self._mass_direction, self._direction)
            solver._mul_jac_vec(
                m, d, self._context, self._direction, self._jac_direction, self._context.done, subtract_aref=False
            )
            wp.launch(
                _line_search,
                dim=(d.nworld, 32),
                block_dim=32,
                inputs=[
                    d.ne,
                    d.nf,
                    d.nefc,
                    d.efc.D,
                    d.efc.frictionloss,
                    self._context.Jaref,
                    self._jac_direction,
                    wp.from_torch(gradient.contiguous()),
                    self._direction,
                    self._mass_direction,
                    self._alpha,
                ],
                device=self.device,
            )
            # The gradient is A.T g, so history must use the accepted latent update x,
            # in the same coordinates as a += A x / dt**2, not physical body motion J A x.
            wp.launch(
                _apply_update,
                dim=(d.nworld, max(m.nv, self._body_indices_wp.shape[1] * 6)),
                inputs=[
                    self._body_indices_wp,
                    wp.from_torch(dq),
                    self._latent,
                    self._alpha,
                    m.opt.timestep,
                    d.qacc,
                    self._applied,
                ],
                device=self.device,
            )
            self.rigid_optimizer.commit(wp.to_torch(self._applied))
        self._objective()
        wp.launch(
            _select_best,
            dim=d.nworld,
            inputs=[self._cost, d.qacc, self._best_cost, self._best, self._rejected, True],
            device=self.device,
        )
        self.last_residual, self.last_cost = self._objective()
        self.rigid_optimizer.reset(wp.to_torch(self._rejected))
        d.solver_niter.fill_(self.neural_iterations)
