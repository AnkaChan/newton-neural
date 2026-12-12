"""The training loop of NeDO rigid: one node per body and all vectors in the body frame.

The learned part of an iteration is a :class:`~nedo_rigid.optimizer.NeDORigidTraining`, the trainable form of the
rigid optimizer of ``SolverNeDO``. This module keeps the states of a batch of training worlds, builds the step
objective around them and applies the proposal of the optimizer.
"""
from dataclasses import dataclass
import math

import torch

from .baseline import baseline_features, full_inertia_pose
from .energy import (StepContext, _wrap, body_gradient, continuous_coordinates, dahl_advance, dof_coordinates, energy, energy_terms,
                     joint_coordinates, rod_strain)
from .lie import quat_relative, quat_exp, quat_log, quat_mul, quat_normalize, quat_rotate, quat_rotate_inv, retract
from .model import RigidModel
from .optimizer import NeDORigidTraining
from .state import History


@dataclass
class Driver:
    """Prescribed smooth paths of the kinematic bodies: a sum of two sines per coordinate."""

    bodies: torch.Tensor       # [K]
    position: torch.Tensor     # [K, 3]
    rotation: torch.Tensor     # [K, 4]
    amplitude: torch.Tensor    # [K, 2, 6]: translation [m], then rotation vector [rad]
    frequency: torch.Tensor    # [K, 2, 6] in Hz
    phase: torch.Tensor        # [K, 2, 6]

    def pose(self, time: torch.Tensor):
        """Pose at `time` [K]. The pose at time zero is (position, rotation)."""
        angle = 2.0 * math.pi * self.frequency * time[:, None, None] + self.phase
        offset = (self.amplitude * (torch.sin(angle) - torch.sin(self.phase))).sum(1)
        return self.position + offset[:, :3], quat_normalize(quat_mul(self.rotation, quat_exp(offset[:, 3:])))

    def to(self, dtype) -> "Driver":
        return Driver(self.bodies, *[value.to(dtype) for value in (self.position, self.rotation, self.amplitude, self.frequency, self.phase)])


POSE_GUESSES = ("full", "velocity", "adaptive-gravity")


class RigidSim:
    """A batch of worlds that advance together. State: centre-of-mass position `x`, rotation `q`,
    world linear velocity `v`, body-frame angular velocity `w`."""

    def __init__(self, model: RigidModel, network: NeDORigidTraining, *, collider=None, driver: Driver | None = None,
                 iterations: int = 10):
        self.model, self.network, self.collider, self.driver = model, network, collider, driver
        self.graph_network = False
        self.network_replay = None
        self.objective = energy
        self.iterations = iterations
        self.object_count = int(model.object_ids.max().item()) + 1
        self.topology = network.topology(model)
        self.scale_ids = self.topology.group          # scale group of each body [N]
        self.scale_world = self.topology.group_world  # world of each scale group [G]
        bodies, device, dtype = model.bodies, model.world.device, model.mass.dtype
        self.x = torch.zeros((bodies, 3), device=device, dtype=dtype)
        self.q = torch.zeros((bodies, 4), device=device, dtype=dtype)
        self.q[:, 3] = 1.0
        self.v = torch.zeros((bodies, 3), device=device, dtype=dtype)
        self.pose_generator = None
        self.last_acceleration = torch.zeros_like(self.v)
        self.has_acceleration = torch.zeros(model.worlds, dtype=torch.bool, device=device)
        self.w = torch.zeros((bodies, 3), device=device, dtype=dtype)
        self.time = torch.zeros(model.worlds, device=device, dtype=dtype)
        self.history = self.initial_history()
        default_log = self.history.log_scale[0].clone()
        radius = math.log(network.scale_carry_ratio)
        self.min_carry_log = default_log - radius
        self.max_carry_log = default_log + radius
        self.candidate = self.context = self.pending = None
        self.dof_value = None
        # (bodies, x, q): the pose that kinematic bodies take at the end of the next step. None: they do not move.
        self.kinematic_target = None
        # Dahl friction state of the rod joints: (strain, strain change, stress) [R, 3] at the end of the last step.
        self.dahl = None
        # Worlds can have different iteration budgets, so each world counts its own iterations.
        self.iteration = torch.zeros(model.worlds, dtype=torch.int64, device=device)
        self.budget = torch.full((model.worlds,), iterations, dtype=torch.int64, device=device)
        # A frozen world gets no update until its next reset (set after a non-finite proposal).
        self.frozen = torch.zeros(model.worlds, dtype=torch.bool, device=device)
        self.contact_scale = 1.0
        self.position_limit = 1.0e3     # [m] see `iterate`

    def initial_history(self) -> History:
        model = self.model
        zeros = torch.zeros((model.bodies, 6), device=model.world.device, dtype=model.mass.dtype)
        log_scale = zeros.new_tensor([self.network.initial_scale, self.network.initial_rotational_scale]).log()
        window = self.network.history_window
        older = zeros.new_zeros((model.bodies, 12 * (window - 1))) if window > 1 else None
        return History(zeros, zeros.clone(), log_scale.expand(len(self.scale_world), 2).clone(), older)

    def reset_history(self, worlds: torch.Tensor):
        """Fresh optimizer state for the given worlds (bool [W])."""
        fresh = self.initial_history()
        bodies = worlds[self.model.world]
        scale_mask = worlds[self.scale_world][:, None]
        self.history = History(torch.where(bodies[:, None], fresh.last_gradient, self.history.last_gradient),
                               torch.where(bodies[:, None], fresh.last_update, self.history.last_update),
                               torch.where(scale_mask, fresh.log_scale, self.history.log_scale),
                               None if fresh.older is None else torch.where(bodies[:, None], fresh.older, self.history.older))

    @staticmethod
    def transport_history(history, old_q, new_q):
        """Express every stored vector in the candidate body's new coordinate frame."""
        relative = quat_relative(new_q, old_q)
        def rotate(value):
            vectors = value.reshape(len(relative), -1, 3)
            return quat_rotate(relative[:, None], vectors).reshape_as(value)
        return History(rotate(history.last_gradient), rotate(history.last_update), history.log_scale,
                       None if history.older is None else rotate(history.older))

    def sample_training_initializations(self, seed: int):
        """Draw one uniform pose guess per world when it starts a physical step."""
        self.pose_generator = torch.Generator(device=self.x.device).manual_seed(seed)
        self.pose_counts = torch.zeros(len(POSE_GUESSES), dtype=torch.long, device=self.x.device)

    @torch.no_grad()
    def prepare(self, worlds: torch.Tensor | None = None, *, pose_guess: str | None = None):
        """Start a time step at the inertial pose and detect the contacts of this step.

        `worlds` (bool [W]) limits this to some worlds; the others stay inside their current step."""
        model = self.model
        h = model.timestep[model.world][:, None]
        angular_momentum = (model.inertia @ self.w[:, :, None]).squeeze(-1)
        # Evaluate the free spin midway through the step in the rotating body frame.
        mid_momentum = quat_rotate_inv(quat_exp(0.5 * h * self.w), angular_momentum)
        spin = torch.linalg.solve(model.inertia, mid_momentum.unsqueeze(-1)).squeeze(-1)
        target_x = self.x + h * self.v
        target_q = quat_normalize(quat_mul(self.q, quat_exp(h * spin)))
        target_q = torch.where((spin == 0).all(-1, keepdim=True), self.q, target_q)
        fixed = model.kinematic
        if self.driver is not None:
            driver = self.driver
            kin_x, kin_q = driver.pose((self.time + model.timestep)[model.world[driver.bodies]])
            target_x[driver.bodies], target_q[driver.bodies] = kin_x, kin_q
            fixed = fixed.clone()
            fixed[driver.bodies] = False
        if self.kinematic_target is not None:
            bodies, kin_x, kin_q = self.kinematic_target
            target_x[bodies], target_q[bodies] = kin_x, kin_q
            fixed = fixed.clone()
            fixed[bodies] = False
        target_x[fixed], target_q[fixed] = self.x[fixed], self.q[fixed]
        start_dof = start_rate = None
        if len(model.dof_joint):
            # `dof_value` follows each joint coordinate without the jump at 180 degrees. A caller may set it before the
            # first step when a joint starts beyond half a turn.
            raw = dof_coordinates(model, *joint_coordinates(model, self.x, self.q))
            last = self.dof_value
            # A coordinate that is NaN marks a world with a new state (a reset in training): it starts anew.
            fresh = torch.ones_like(raw, dtype=torch.bool) if last is None else torch.isnan(last)
            last = torch.where(fresh, raw, raw if last is None else last)
            self.dof_value = torch.where(fresh, raw, continuous_coordinates(model, raw, last))
            start_dof = self.dof_value
            # Velocity of each joint coordinate over the last step (zero before the first step); the armature term uses it.
            dof_h = model.timestep[model.joint_world[model.dof_joint]]
            start_rate = (self.dof_value - last) / dof_h
        rod_stress = None
        if model.rod_dahl_eps is not None:
            assert worlds is None, "Dahl friction: all worlds step together"
            # Newton's rule: the strain at the step start, with the kinematic bodies already at their new pose.
            pose_x, pose_q = self.x.clone(), self.q.clone()
            pose_x[~fixed & model.kinematic], pose_q[~fixed & model.kinematic] = target_x[~fixed & model.kinematic], target_q[~fixed & model.kinematic]
            strain = rod_strain(model, pose_x, pose_q)[:, 3:]
            if self.dahl is None:
                self.dahl = (strain, torch.zeros_like(strain), torch.zeros_like(strain))
            last_strain, last_change, stress = self.dahl
            limit = model.rod_ke[:, 3:] * model.rod_dahl_eps[:, None]
            change = strain - last_strain
            change = torch.cat((change[:, :2], _wrap(change[:, 2:])), -1)
            rod_stress = dahl_advance(change, last_change, stress, limit, model.rod_dahl_tau[:, None])
            rod_stress = torch.maximum(torch.minimum(rod_stress, limit), -limit)
        guess_x, guess_q = target_x, target_q
        if self.network.step_history == "reset-scale":
            previous = self.history.log_scale
            initial = previous.new_tensor([self.network.initial_scale, self.network.initial_rotational_scale]).log()
            self.history.log_scale = (initial.expand_as(previous) if worlds is None else
                                      torch.where(worlds[self.scale_world, None], initial, previous))
        elif self.network.step_history != "carry":
            selected = torch.ones_like(self.frozen) if worlds is None else worlds
            previous_scale = self.history.log_scale
            self.reset_history(selected)
            if self.network.step_history == "keep-scale":
                self.history.log_scale = previous_scale
        previous = self.history.log_scale
        bounded = torch.clamp(previous, self.min_carry_log, self.max_carry_log)
        self.history.log_scale = bounded if worlds is None else torch.where(
            worlds[self.scale_world, None], bounded, previous)
        mode = self.network.pose_guess if pose_guess is None else pose_guess
        if mode != "mixed" and mode not in POSE_GUESSES:
            raise ValueError(f"Unknown pose initialization {mode!r}")
        modes = None
        if mode == "mixed":
            if self.pose_generator is None:
                mode = "full"  # deterministic inference default
            else:
                per_world = torch.randint(len(POSE_GUESSES), (model.worlds,), device=self.x.device,
                                          generator=self.pose_generator)
                selected = torch.ones_like(self.frozen) if worlds is None else worlds
                self.pose_counts += torch.stack([(selected & (per_world == i)).sum()
                                                 for i in range(len(POSE_GUESSES))])
                modes = per_world[model.world, None]
        if mode != "velocity":
            gravity = model.gravity[model.world]
            if mode in ("adaptive-gravity", "mixed"):
                denom = gravity.square().sum(-1, keepdim=True)
                fraction = (self.last_acceleration * gravity).sum(-1, keepdim=True) / torch.where(denom > 0, denom, 1)
                weight = torch.where(self.has_acceleration[model.world, None], fraction.clamp(0, 1), 1)
                if modes is not None:
                    weight = torch.where(modes == POSE_GUESSES.index("adaptive-gravity"), weight, 1)
                gravity = gravity * weight
            guess_x, guess_q = full_inertia_pose(model, self.q, self.w, target_x, target_q, h, gravity=gravity)
        if mode == "velocity" or modes is not None:
            free_q = quat_normalize(quat_mul(self.q, quat_exp(h * self.w)))
            velocity_q = torch.where(model.kinematic[:, None], target_q, free_q)
            if modes is None:
                guess_q = velocity_q
            else:
                use_velocity = modes == POSE_GUESSES.index("velocity")
                guess_x = torch.where(use_velocity, target_x, guess_x)
                guess_q = torch.where(use_velocity, velocity_q, guess_q)
        old_q = self.candidate[1] if self.candidate is not None else self.q
        # Reset worlds may have been teleported. Their history is already zero.
        next_q = guess_q if worlds is None else torch.where(worlds[model.world, None], guess_q, old_q)
        self.history = self.transport_history(self.history, old_q, next_q)
        if worlds is None or self.context is None:
            contacts = self.collider.detect(guess_x, guess_q) if self.collider is not None else None
            self.context = StepContext(target_x, target_q, self.x.clone(), self.q.clone(), contacts, self.contact_scale, start_dof,
                                       start_rate, rod_stress, True)
            self.candidate = (guess_x.clone(), guess_q.clone())
            self.iteration.zero_()
            return
        old, body = self.context, worlds[model.world][:, None]
        pose_x, pose_q = torch.where(body, guess_x, self.candidate[0]), torch.where(body, guess_q, self.candidate[1])
        contacts = None
        if self.collider is not None:
            new = self.collider.detect(pose_x, pose_q)
            keep = (~worlds[old.contacts.world]).nonzero().flatten()
            take = worlds[new.world].nonzero().flatten()
            contacts = type(new)(*[None if a is None or b is None else torch.cat((a[keep], b[take]))
                                   for a, b in zip(vars(old.contacts).values(), vars(new).values())])
        if start_dof is not None:
            start_dof = torch.where(worlds[model.joint_world[model.dof_joint]], start_dof, old.start_dof)
            start_rate = torch.where(worlds[model.joint_world[model.dof_joint]], start_rate, old.start_dof_rate)
        self.context = StepContext(torch.where(body, target_x, old.target_x), torch.where(body, target_q, old.target_q),
                                   torch.where(body, self.x, old.start_x), torch.where(body, self.q, old.start_q),
                                   contacts, self.contact_scale, start_dof, start_rate, margin_contact=True)
        self.candidate = (pose_x, pose_q)
        self.iteration[worlds] = 0

    def features(self, gradient):
        model = self.model
        return baseline_features(gradient, self.history, model.kinematic, model.object_ids, self.object_count)

    def iterate(self):
        """One optimizer iteration. Returns the objective after the update per world and a validity flag per world.
        With autograd on, the objective carries the gradient to the network weights."""
        model = self.model
        x, q = self.candidate
        gradient, before = body_gradient(model, x, q, self.context, self.objective)
        features, raw_gradient = self.features(gradient)
        if self.graph_network:
            from .training_graph import network_proposal
            direction, log_scale = network_proposal(self, features, self.history.log_scale)
        else:
            direction, log_scale = self.network.propose(features, self.history.log_scale, self.topology)
        direction = direction.masked_fill((model.kinematic | self.frozen[model.world])[:, None], 0.)
        body_log_scale = log_scale[self.scale_ids].repeat_interleave(3, dim=-1)
        scale = body_log_scale.exp()
        update = scale * direction
        new_x, new_q = retract(x, q, update)
        stored_update = direction.detach()
        after = self.objective(model, new_x, new_q, self.context)
        # A body that leaves the position limit makes its world invalid, like a non-finite update. Far-away bodies
        # also break the collision detection: at 1e12 m all bodies overlap in float32 and the contact count explodes.
        bad_body = ~torch.isfinite(update).all(-1) | (new_x.abs().amax(-1) > self.position_limit)
        bad_world = torch.zeros(model.worlds, dtype=torch.bool, device=after.device).index_fill_(0, model.world[bad_body], True)
        valid = torch.isfinite(after) & ~bad_world
        scale_ok = torch.isfinite(scale) & torch.isfinite(body_log_scale) & torch.isfinite(stored_update)
        valid &= torch.segment_reduce(scale_ok.all(-1).to(x.dtype), "min", lengths=model.lengths).bool()
        history = History(raw_gradient, stored_update, log_scale.detach(), self.history.shifted())
        self.pending = (new_x.detach(), new_q.detach(), self.transport_history(history, q, new_q.detach()))
        self.before = before
        return after, valid

    @torch.no_grad()
    def accept(self, valid: torch.Tensor | None = None):
        """Take the proposed update. A world with a non-finite proposal keeps its pose, gets a fresh optimizer
        state and is frozen until its next reset."""
        new_x, new_q, self.history = self.pending
        if valid is not None and not bool(valid.all()):
            bad = ~valid
            body = bad[self.model.world][:, None]
            new_x, new_q = torch.where(body, self.candidate[0], new_x), torch.where(body, self.candidate[1], new_q)
            self.reset_history(bad)
            self.frozen |= bad
        self.candidate = (new_x, new_q)
        self.pending = None
        self.iteration += 1

    @torch.no_grad()
    def finish(self, worlds: torch.Tensor | None = None):
        """End the time step of all worlds, or of the given worlds (bool [W])."""
        model = self.model
        h = model.timestep[model.world][:, None]
        new_x, new_q = self.candidate
        v = (new_x - self.x) / h
        selected = torch.ones_like(self.frozen) if worlds is None else worlds
        self.last_acceleration = torch.where(selected[model.world, None], (v - self.v) / h, self.last_acceleration)
        self.has_acceleration |= selected
        if model.rod_dahl_eps is not None:
            last_strain, last_change, stress = self.dahl
            strain = rod_strain(model, new_x, new_q)[:, 3:]
            change = strain - last_strain
            change = torch.cat((change[:, :2], _wrap(change[:, 2:])), -1)
            limit = model.rod_ke[:, 3:] * model.rod_dahl_eps[:, None]
            self.dahl = (strain, change, dahl_advance(change, last_change, stress, limit, model.rod_dahl_tau[:, None]))
        turn = quat_relative(self.q, new_q)
        # Free rotation carries constant world angular momentum. The optimized rotation
        # relative to the inertia target contributes the impulse from the step objective.
        start_momentum = (model.inertia @ self.w.unsqueeze(-1)).squeeze(-1)
        end_momentum = quat_rotate_inv(turn, start_momentum)
        free_spin = torch.linalg.solve(model.inertia, end_momentum.unsqueeze(-1)).squeeze(-1)
        correction = quat_log(quat_relative(self.context.target_q, new_q)) / h
        w = torch.where(model.kinematic[:, None], quat_log(turn) / h, free_spin + correction)
        if worlds is None:
            self.v, self.w, self.x, self.q = v, w, new_x, new_q
            self.time = self.time + model.timestep
            return
        body = worlds[model.world][:, None]
        self.v, self.w = torch.where(body, v, self.v), torch.where(body, w, self.w)
        self.x, self.q = torch.where(body, new_x, self.x), torch.where(body, new_q, self.q)
        self.time = torch.where(worlds, self.time + model.timestep, self.time)

    @torch.no_grad()
    def step(self, iterations: int | None = None, *, pose_guess: str | None = None):
        """One time step of all worlds for inference. Returns the objective per world after the last iteration."""
        self.prepare(pose_guess=pose_guess)
        for _ in range(self.iterations if iterations is None else iterations):
            after, valid = self.iterate()
            if not valid.all():
                raise FloatingPointError("invalid rigid neural proposal")
            self.accept()
        self.finish()
        return after

    def terms(self):
        x, q = self.candidate
        return energy_terms(self.model, x, q, self.context)
