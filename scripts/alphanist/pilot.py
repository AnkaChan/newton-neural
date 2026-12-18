# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bind pilot checkpoints to NeDO embodiments. Keep training and numerical audit paths outside deployment."""

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace

import torch
import warp as wp
from owner_training import average_gradients, owner_optimizers
from torch import nn

from newton_neural.nedo import NeDOFranka, NeDOFreeBody, NeDOHinge, NeDOReduced


def build_optimizer(scope, history, checkpoint=None, *, door=False, root_weights=None):
    """Retain the version-one parameter names and inactive branches for transfer between scenes."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint else None
    if saved is not None:
        if saved["version"] != 1 or saved["scope"] != scope:
            raise ValueError("Incompatible reduced checkpoint version or scale scope")
        sharing = saved.get("root_weights", "shared")
        if root_weights and sharing != root_weights:
            raise ValueError("Requested root weights differ from checkpoint")
        root_weights = sharing
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(394327)
        robot = NeDOFranka()
        first = NeDOFreeBody()
        roots = [first]
        for _ in range(3):
            roots.append(deepcopy(first) if root_weights == "separate" else NeDOFreeBody(share_with=first))
        hinge = NeDOHinge()
        owners = [robot, hinge] if door else [roots[0], roots[1], robot, roots[2], roots[3]]
        network = NeDOReduced(owners, scale_by=scope, history_at_step_start=history)
    weights = nn.Module()
    weights.robot = robot.network
    weights.root_weights = root_weights or "shared"
    if weights.root_weights == "shared":
        weights.root = first.network
    elif weights.root_weights == "separate":
        weights.roots = nn.ModuleList([r.network for r in roots])
    else:
        raise ValueError("Expected shared or separate root weights")
    weights.hinge = hinge.network
    weights.scales = network.scales
    weights.register_buffer("adjacency", robot.adjacency)
    if saved is not None:
        torch.testing.assert_close(saved["network"]["adjacency"], robot.adjacency, rtol=0, atol=0)
        weights.load_state_dict(saved["network"], strict=True)
    network.weights = weights
    return network


def native_solve(solver):
    """Advance the numerical trajectory while an experiment prepares its trainer or peer."""
    solver._native.solve(solver.mjw_model, solver.mjw_data)


class TargetPerturbation:
    """Perturb only the first arm position target during a shadow training solve."""

    def __init__(self, opt, bound, seed):
        mj = opt.mj_model
        joint = opt.optimizer.embodiments[2]._vstart
        candidates = [
            i
            for i, (j, _) in enumerate(mj.actuator_trnid)
            if j >= 0 and mj.jnt_dofadr[j] == joint and mj.actuator_biasprm[i, 1] < 0
        ]
        if len(candidates) != 1 or mj.na:
            raise ValueError("Perturbation requires a unique stateless position drive")
        self.actuator = candidates[0]
        self.bound = bound
        self.generator = torch.Generator(device=opt._acceleration.device).manual_seed(seed)
        self.changed = 0

    @contextmanager
    def sample(self, opt):
        m, d = opt.mjw_model, opt.mjw_data
        control = wp.to_torch(d.ctrl)[:, self.actuator]
        original = control.clone()
        smooth_force = wp.to_torch(d.qfrc_smooth).clone()
        noise = torch.rand((d.nworld, 2), generator=self.generator, device=opt._acceleration.device)
        delta = (noise[:, 0] < 0.25) * (2 * noise[:, 1] - 1) * self.bound
        self.changed += int(delta.count_nonzero())
        try:
            control.add_(delta)
            opt._forward.fwd_actuation(m, d)
            opt._forward.fwd_acceleration(m, d, factorize=True)
            yield
        finally:
            control.copy_(original)
            opt._forward.fwd_actuation(m, d)
            opt._forward.fwd_acceleration(m, d, factorize=True)
            torch.testing.assert_close(wp.to_torch(d.qfrc_smooth), smooth_force)


@dataclass
class Proposal:
    """Hold one native trial until every contributing world and worker has voted."""

    solver: object
    direction: torch.Tensor
    logs: torch.Tensor
    gradient: torch.Tensor
    change: torch.Tensor
    before: torch.Tensor | None
    invalid: torch.Tensor | None
    diagnostics: tuple

    def freeze_invalid(self):
        opt = self.solver
        opt.optimizer.freeze_invalid(self.invalid)
        opt._acceleration.copy_(torch.where(opt.optimizer.frozen[:, None], self.before, opt._acceleration))
        opt._objective()


class Trainer:
    """One detached physical proposal per update. Differentiate the raw proposal before line search."""

    def __init__(self, network, updates, *, native_starts=True, perturbation=None):
        if perturbation is not None and not native_starts:
            raise ValueError("Target perturbation requires native starts")
        self.native_starts = native_starts
        self.perturbation = perturbation
        self.target = updates
        self.metrics = []
        self.skipped = 0
        self.joint = getattr(network, "metadata", {}).get("embodied") == "joint"
        if getattr(network, "metadata", {}).get("embodied") in ("plain", "inertia"):
            self.optimizers = owner_optimizers(network)
        else:
            matrices, other = [], []
            for name, param in network.named_parameters():
                output = "direction.2." in name or name.startswith(("scales.2.", "direction_head.2.", "scale_head.2."))
                (matrices if param.ndim == 2 and not output else other).append(param)
            self.optimizers = [
                torch.optim.Muon(matrices, lr=3.5e-5, adjust_lr_fn="match_rms_adamw"),
                torch.optim.AdamW(other, lr=3.5e-5),
            ]
        self.schedules = [torch.optim.lr_scheduler.CosineAnnealingLR(o, 1000000, eta_min=1e-7) for o in self.optimizers]

    @property
    def complete(self):
        return len(self.metrics) >= self.target

    def run(self, solver):
        """Train on a shadow solve or advance the learned trajectory directly."""
        if not self.native_starts:
            self._iterate(solver)
            return
        if not self.complete:
            overflow = wp.clone(solver.mjw_data.overflow)
            try:
                with self.perturbation.sample(solver) if self.perturbation else nullcontext():
                    self._iterate(solver)
                    budgets = getattr(solver.optimizer, "budgets", None)
                    if budgets is not None:
                        wp.to_torch(solver.mjw_data.solver_niter).view(-1).copy_(budgets.clamp_max(self.limit))
            finally:
                wp.copy(solver.mjw_data.overflow, overflow)
        native_solve(solver)

    def _iterate(self, solver):
        optimizer = solver.optimizer
        solver._start(optimizer)
        dt2 = solver._displacement_factor(optimizer)
        solver._objective()
        limit = self.iteration_limit(solver)
        for iteration in range(1, limit + 1):
            if self.complete:
                solver._advance(optimizer, solver.rejections, dt2)
                continue
            self.begin_iteration(optimizer, iteration)
            self.train_iteration(solver, dt2)
        solver.mjw_data.solver_niter.fill_(limit)

    def train_iteration(self, solver, dt2, companion=None):
        """Train on one proposal and commit the realized step to each active world."""
        optimizer = solver.optimizer
        a = solver._acceleration
        before, prior = a.clone(), solver.last_cost.clone()
        direction, logs = self.propose(solver, solver.last_residual.clone(), dt2, companion)
        if solver.line_search:
            # The loss uses the full trial. Start the search at the original acceleration.
            a.copy_(before)
            solver._objective()
            solver._apply(optimizer, solver.rejections, dt2, direction, logs)
        else:
            scale = logs.exp().index_select(1, optimizer.scale_groups)
            solver._commit_direct(optimizer, dt2, before, scale, logs)
        if direction is not None:
            self.accepted(a, before, solver.last_cost, prior, solver.last_residual)

    def iteration_limit(self, solver):
        budgets = getattr(solver.optimizer, "budgets", None)
        if budgets is None:
            return solver.neural_iterations
        # All workers must take the same number of collective steps.
        maximum = budgets.max()
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(maximum, op=torch.distributed.ReduceOp.MAX)
        self.limit = min(int(maximum), self.target - len(self.metrics))
        return self.limit

    def begin_iteration(self, optimizer, iteration):
        if getattr(optimizer, "budgets", None) is not None:
            optimizer.active = optimizer.budgets >= iteration
            if getattr(optimizer, "frozen", None) is not None:
                optimizer.active.logical_and_(~optimizer.frozen)

    def _backward_proposal(self, opt, features, dt2, count):
        """Accumulate this layout's normalized head gradients with a shared world denominator."""
        before = None
        with torch.enable_grad():
            direction, logs = opt.optimizer(features)
            step = direction * logs.exp().index_select(1, opt.optimizer.scale_groups)
        prior = wp.to_torch(opt._cost).clone()
        active = getattr(opt.optimizer, "active", None)
        delta = step.detach() if dt2 is None else step.detach() / dt2
        if active is not None:
            delta = torch.where(active[:, None], delta, 0.0)
        if self.joint and active is not None:
            before = opt._acceleration.clone()
        opt._acceleration.add_(delta)
        gradient, cost = opt._objective()
        # Use the native gradient for F(a) or for h² F(z/h²) in displacement coordinates.
        heads = (direction, logs)
        if active is not None:
            gradient = torch.where(active[:, None], gradient, 0.0)
        responses = torch.autograd.grad(step, heads, gradient, retain_graph=True)
        torch.autograd.backward(heads, [nn.functional.normalize(x, dim=1) / count for x in responses])
        invalid = None
        if self.joint and active is not None:
            scale = logs.detach().exp()
            invalid = active & ~(
                torch.isfinite(gradient).all(1)
                & torch.isfinite(cost)
                & torch.isfinite(delta).all(1)
                & torch.isfinite(scale).all(1)
                & (scale > 0).all(1)
                & torch.isfinite(responses[0]).all(1)
                & torch.isfinite(responses[1]).all(1)
            )
        return Proposal(
            opt,
            direction.detach(),
            logs.detach(),
            gradient,
            cost - prior,
            before,
            invalid,
            (features, delta, gradient, *responses),
        )

    def propose(self, opt, features, dt2, companion=None):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)
        active = getattr(opt.optimizer, "active", None)
        count = len(features)
        if active is not None:
            count = active.float().sum()
            if companion is not None:
                count += companion.optimizer.active.float().sum()
            if torch.distributed.is_initialized():
                # average_gradients takes the mean across ranks, including ranks with fewer active worlds.
                torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.AVG)
        primary = self._backward_proposal(opt, features, dt2, count)
        trials = [primary]
        if companion is not None:
            trials.append(self._backward_proposal(companion, companion.last_residual.clone(), None, count))
        if torch.distributed.is_initialized():
            average_gradients(opt.optimizer.weights)
        if self.joint and active is not None:
            norm = nn.utils.get_total_norm([p.grad for p in opt.optimizer.weights.parameters()])
            invalid = primary.invalid
            if companion is not None:
                invalid = torch.cat((invalid, trials[1].invalid))
            skip = invalid.any() | ~norm.isfinite() | (count == 0)
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(skip, op=torch.distributed.ReduceOp.MAX)
            if bool(skip):
                self.skipped += 1
                if self.skipped <= 5 or self.skipped % 100 == 0:
                    print(
                        "Skipped joint update",
                        self.skipped,
                        "effective",
                        len(self.metrics),
                        "bad worlds",
                        invalid.sum().item(),
                        "parameter norm",
                        norm.item(),
                        "nonfinite inputs, steps, gradients, head derivatives",
                        *(int((~x.isfinite()).sum()) for trial in trials for x in trial.diagnostics),
                        flush=True,
                    )
                for trial in trials:
                    trial.freeze_invalid()
                if companion is not None:
                    self._commit_companion(trials[1])
                return None, primary.logs
        else:
            norm = nn.utils.clip_grad_norm_(opt.optimizer.weights.parameters(), float("inf"), error_if_nonfinite=True)
        for optimizer, schedule in zip(self.optimizers, self.schedules, strict=True):
            optimizer.step()
            schedule.step()
        if companion is not None:
            self._commit_companion(trials[1])
        self.active = active
        self.metrics.append(
            torch.stack(
                (self.mean(primary.change), self.mean(primary.gradient.norm(dim=1, dtype=torch.float64)), norm)
            ).tolist()
        )
        return primary.direction, primary.logs

    @staticmethod
    def _commit_companion(trial):
        solver = trial.solver
        scale = trial.logs.exp().index_select(1, solver.optimizer.scale_groups)
        solver._commit_direct(solver.optimizer, None, trial.before, scale, trial.logs)

    def mean(self, values):
        if self.active is None:
            return values.mean()
        return torch.where(self.active, values, 0.0).sum() / self.active.sum().clamp_min(1)

    def accepted(self, a, before, cost, old_cost, g):
        zero = self.mean((a == before).all(1).float())
        self.metrics[-1].extend(
            torch.stack((self.mean(cost - old_cost), self.mean(g.norm(dim=1, dtype=torch.float64)), zero)).tolist()
        )

    def save(self, path, opt):
        with path.open("xb") as file:
            torch.save(
                {
                    "version": 1,
                    **getattr(opt.optimizer.weights, "metadata", {}),
                    "root_weights": opt.optimizer.weights.root_weights,
                    "scope": opt.optimizer.scale_by,
                    "step_rule": "line_search" if opt.line_search else "direct",
                    "network": opt.optimizer.weights.state_dict(),
                    "updates": len(self.metrics),
                },
                file,
            )


class PairedAudit:
    """Compare checkpoints on one assembly. Only the native solve advances the policy trajectory."""

    owners = ("table", "board", "franka", "fixture", "held")
    columns = (
        "cost_gap",
        "gradient_norm",
        "acceleration_error",
        "reaction_error",
        "different_states",
        *(f"{name}_gradient_norm" for name in owners),
    )

    def __init__(self, peer):
        self.peer = peer
        self.records = {}
        self.snapshots = {}
        self.parity = {}
        self.by_weights = False

    def check_first_step(self, opt):
        """Compare a single Newton step on this assembly to the native one-iteration solve."""
        from mujoco_warp._src import solver, types

        m, d, ctx = opt.mjw_model, opt.mjw_data, opt._context
        first = replace(
            m,
            opt=replace(
                m.opt,
                iterations=1,
                graph_conditional=False,
                warn_overflow=m.opt.warn_overflow & ~types.OverflowType.ITERATIONS,
            ),
        )

        def error(actual, expected):
            return ((actual - expected).norm(dim=1) / expected.norm(dim=1).clamp_min(1)).max().item()

        # Measure variation from assembling a second Newton direction with unordered atomics.
        solver.solve(first, d)
        independent = opt._acceleration.clone()
        native = solver.create_solver_context(first, d, inplace_cholesky=True)
        opt._start(opt.optimizer)
        solver.init_context(first, d, native, grad=False)
        solver._update_gradient(first, d, native)
        direction = wp.to_torch(native.search).clone()
        gradient = wp.to_torch(native.grad)[:, : m.nv].clone()
        solver._linesearch(first, d, native)
        solver._update_constraint(first, d, native)
        reference = opt._acceleration.clone()
        native_reaction = wp.to_torch(d.qfrc_constraint).clone()

        opt._start(opt.optimizer)
        g, _ = opt._objective()
        self.parity["independent_native_repeat"] = error(reference, independent)
        self.parity["initial_gradient"] = error(g, gradient)
        opt._search(direction)
        self.parity["same_direction_acceleration"] = error(opt._acceleration, reference)
        self.parity["same_direction_alpha"] = error(wp.to_torch(ctx.alpha)[:, None], wp.to_torch(native.alpha)[:, None])
        opt._objective()
        self.parity["fresh_reaction"] = error(wp.to_torch(d.qfrc_constraint), native_reaction)

    def label(self, network):
        return network.weights.root_weights if self.by_weights else network.scale_by

    def run(self, opt):
        network = opt.optimizer
        self.by_weights = network.scale_by == self.peer.scale_by
        if self.by_weights == (network.weights.root_weights == self.peer.weights.root_weights):
            raise ValueError("Vary exactly one of scale scope and root weight sharing")
        d = opt.mjw_data
        overflow = wp.clone(d.overflow)
        if not self.parity:
            self.peer_rejections = torch.zeros_like(opt.rejections)
            self.check_first_step(opt)
            wp.copy(d.overflow, overflow)

        def observe(candidate, k, g, cost):
            if k in (0, 1, 5, 10, 30, 60, opt.neural_iterations):
                self.snapshots[self.label(candidate), k] = (
                    cost.clone(),
                    g.clone(),
                    opt._acceleration.clone(),
                    wp.to_torch(d.qfrc_constraint).clone(),
                    wp.to_torch(d.efc.state).clone(),
                )

        for candidate, counts in ((network, opt.rejections), (self.peer, self.peer_rejections)):
            opt._start(candidate)
            dt2 = opt._displacement_factor(candidate)
            observe(candidate, 0, *opt._objective())
            for k in range(1, opt.neural_iterations + 1):
                opt._advance(candidate, counts, dt2)
                observe(candidate, k, opt.last_residual, opt.last_cost)
            wp.copy(d.overflow, overflow)
        opt._native.solve(opt.mjw_model, d)
        # Compare freshly evaluated reactions at all accelerations. MJWarp can reconstruct
        # its final force from a scaled gradient after an unchanged active set.
        outputs = (d.efc.Ma, d.efc.state, d.efc.force, d.qfrc_constraint)
        backup = [wp.clone(x) for x in outputs]
        native_grad, native_cost = opt._objective()
        reaction = wp.to_torch(d.qfrc_constraint)
        state = wp.to_torch(d.efc.state)
        mask = torch.arange(state.shape[1], device=state.device)[None, :] < wp.to_torch(d.nefc)[:, None]
        for (scope, k), (cost, residual, a, force, active) in self.snapshots.items():
            values = (
                cost - native_cost,
                residual.norm(dim=1),
                (a - opt._acceleration).norm(dim=1),
                (force - reaction).norm(dim=1),
                ((active != state) & mask).sum(dim=1),
                *(block.norm(dim=1) for block in residual.split([6, 6, 9, 6, 6], dim=1)),
            )
            self.records.setdefault(f"{scope}-{k}", []).append(torch.stack(values, dim=1))
        self.records.setdefault("native", []).append(native_grad.norm(dim=1, keepdim=True))
        self.snapshots.clear()
        for dst, src in zip(outputs, backup, strict=True):
            wp.copy(dst, src)

    def summary(self):
        result = {}
        for name, rows in self.records.items():
            batch = torch.cat(rows)
            columns = ("gradient_norm",) if name == "native" else self.columns
            result[name] = {"samples": len(batch)}
            for i, column in enumerate(columns):
                values = batch[:, i]
                result[name][column] = {
                    "mean": values.mean().item(),
                    "median": values.median().item(),
                    "p95": values.quantile(0.95).item(),
                    "maximum": values.max().item(),
                }
        return result
