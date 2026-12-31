"""Schedule deformable episodes and advance the solver state owned by each training slot."""

from dataclasses import asdict, dataclass, fields, is_dataclass, replace
import math
from contextlib import contextmanager

import torch

from ..data.sequence import Sequence
from ..sim.builder import ModelBuilder
from ..sim.control import Control
from ..sim.model import Material, TetMaterial
from ..sim.contacts import CollisionInfo
from ..sim.state import CollisionSnapshot, History, State
from ..solver.solver_learned import SolverLearned
from .data_manager import make_data_manager
from .schedule import horizons
from .batch import prepare_batch


def control_at(sequence, frame, device):
    pins = sequence.pins_at(frame + 1)
    return Control(sequence.body_at(frame).to(device), sequence.body_at(frame + 1).to(device),
                   None if pins is None else pins.to(device))


def augment(sequence, config, generator, gravity_axis):
    def uniform(low=0.0, high=1.0):
        return low + (high - low) * float(torch.rand((), generator=generator))

    horizontal = [i for i in range(3) if i != gravity_axis]
    if uniform() < config.tilt_probability:
        angle, azimuth = math.radians(uniform(0, config.tilt_max_degrees)), uniform(0, 2 * math.pi)
        axis = sequence.rest.new_zeros(3)
        axis[horizontal] = axis.new_tensor([math.cos(azimuth), math.sin(azimuth)])
        pivot = sequence.body_frames[0].mean(0)

        def rotate(vectors):
            return (vectors * math.cos(angle) + torch.linalg.cross(axis.expand_as(vectors), vectors) * math.sin(angle)
                    + (vectors * axis).sum(-1, keepdim=True) * axis * (1 - math.cos(angle)))

        sequence = replace(sequence,
                           initial_positions=pivot + rotate(sequence.initial_positions - pivot),
                           initial_velocity=rotate(sequence.initial_velocity),
                           body_frames=pivot + rotate(sequence.body_frames - pivot),
                           pin_frames=None if sequence.pin_frames is None else pivot + rotate(sequence.pin_frames - pivot))
    if uniform() < config.free_fall_probability:
        body, rest = sequence.body_frames[0], sequence.rest
        offset = body.mean(0) - rest.mean(0)
        offset[gravity_axis] = body[:, gravity_axis].max() + uniform(*config.free_fall_height) - rest[:, gravity_axis].min()
        radius, angle = config.free_fall_horizontal_radius * math.sqrt(uniform()), uniform(0, 2 * math.pi)
        offset[horizontal] += offset.new_tensor([radius * math.cos(angle), radius * math.sin(angle)])
        sequence = replace(sequence, initial_positions=rest + offset,
                           initial_velocity=torch.zeros_like(rest),
                           pin_mask=torch.zeros_like(sequence.pin_mask), pin_frames=None)
    return sequence


def stiffness_from_numbers(config, physics, generator, sequence, density):
    """Membrane and bending stiffness from dimensionless numbers; see TrainConfig.stiffness_number_range.

    Returns the material values and the two numbers (membrane, bending); (empty, None) without cloth.
    """
    def log_uniform(low, high):
        return math.exp(math.log(low) + float(torch.rand((), generator=generator)) * math.log(high / low))

    faces = sequence.faces
    if not len(faces):                                                    # a scene of solids only: no cloth to set
        return {}, None
    edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    rest_length = (sequence.rest[edges[:, 0]] - sequence.rest[edges[:, 1]]).norm(dim=-1)
    start_length = (sequence.initial_positions[edges[:, 0]] - sequence.initial_positions[edges[:, 1]]).norm(dim=-1)
    length = float(rest_length.mean())
    unit = density * length ** 2 / sequence.dt ** 2                       # N/m for one stiffness number
    corners = sequence.rest[faces]
    size = math.sqrt(0.5 * float(torch.linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]).norm(dim=-1).sum()))
    strain = float(torch.quantile((start_length / rest_length - 1).abs(), 0.99))
    low, high = config.stiffness_number_range
    low = max(low, physics.gravity * size * density / (config.stiffness_gravity_strain * unit))
    high = min(high, config.stiffness_start_load / max(strain, 1e-9))
    membrane = log_uniform(min(low, high), high) if low < high else high
    bending = log_uniform(config.bending_number_min, membrane)
    bounds = config.poisson_range
    ratio = bounds[0] + (bounds[1] - bounds[0]) * float(torch.rand((), generator=generator))
    tri_ke = membrane * unit
    return ({"tri_ke": tri_ke, "tri_ka": tri_ke * 2 * ratio / (1 - ratio), "edge_ke": bending * unit * length},
            (membrane, bending))


def cpu_fields(instance):
    """Store checkpoint data without pickling application classes."""
    result = {}
    for item in fields(instance):
        value = getattr(instance, item.name)
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
        elif is_dataclass(value):
            value = cpu_fields(value)
        result[item.name] = value
    return result


@dataclass
class Episode:
    sequence: Sequence
    solver: SolverLearned
    state: State
    control: Control
    cloth_contact: bool

    def checkpoint(self):
        return dict(sequence=cpu_fields(self.sequence), state=cpu_fields(replace(self.state, body_contact=None)),
                    material=asdict(self.solver.model.material), cloth_contact=self.cloth_contact,
                    iterations=self.solver.config.iterations)


class EpisodePool:
    def __init__(self, config, network, device, generator, *, saved=None, step=0):
        self.config, self.network, self.device = config, network, device
        self.generator = generator
        self.data_manager = make_data_manager(config.data, config.seed, config.physics, saved=saved)
        self.episodes = []
        self.resets = 0
        self._builder_cache = {}
        self._pending = []
        self._defer_preparation = True
        if saved is None:
            for _ in range(config.train.environment_slots):
                self.episodes.append(self.new_episode(step))
        else:
            self.resets = saved["resets"]
            for record in saved["episodes"]:
                sequence = Sequence(**record["sequence"])
                state = dict(record["state"])
                if state["history"] is not None:
                    state["history"] = History(**{k: v if v is None else v.to(device) for k, v in state["history"].items()})
                state["body_contact"] = None
                if state["collision_snapshot"] is not None:
                    snapshot = state["collision_snapshot"]
                    state["collision_snapshot"] = CollisionSnapshot(
                        snapshot["reference"].to(device),
                        CollisionInfo(**{k: v.to(device) for k, v in snapshot["contacts"].items()}))
                for name, value in state.items():
                    if isinstance(value, torch.Tensor):
                        state[name] = value.to(device)
                self.episodes.append(self.build_episode(sequence, Material(**record["material"]),
                                                        record["cloth_contact"], State(**state),
                                                        iterations=record["iterations"]))

        self._defer_preparation = False
        self._prepare_pending()

    @property
    def dataset(self):
        return self.data_manager.dataset

    @property
    def quality(self):
        return self.data_manager.quality

    def _prepare_pending(self):
        prepare_batch(self._pending)
        self._pending.clear()

    @contextmanager
    def batch_preparation(self):
        self._defer_preparation = True
        try:
            yield
            self._prepare_pending()
        finally:
            self._defer_preparation = False

    def _prepare(self, episode):
        if self._defer_preparation:
            self._pending.append(episode)
        else:
            episode.solver.prepare(episode.state, episode.control)

    def build_episode(self, sequence, material, cloth_contact, state=None, *, iterations=None):
        inputs = (sequence.rest, sequence.faces, sequence.pin_mask)
        # Optional geometry of a scene with tets or with several objects.
        optional = {name: getattr(sequence, name) for name in ("tets", "objects") if getattr(sequence, name) is not None}
        inputs += tuple(optional.values())
        key = (sequence.source, sequence.metadata.get("garment", ""), bool(sequence.pin_mask.any()), *optional)
        cached = self._builder_cache.get(key)
        if cached is None or any(current.dtype != saved.dtype or not torch.equal(current, saved)
                                 for current, saved in zip(inputs, cached[0])):
            inputs = tuple(tensor.detach().clone() for tensor in inputs)
            cached = inputs, ModelBuilder(inputs[0].to(self.device), inputs[1].to(self.device), pinned=inputs[2].to(self.device),
                                          **{name: tensor.to(self.device) for name, tensor in zip(optional, inputs[3:])})
            self._builder_cache[key] = cached
        physics = replace(self.config.physics, timestep=sequence.dt)
        if "cloth_friction" in sequence.metadata:
            physics = replace(physics, cloth_friction_coefficient=sequence.metadata["cloth_friction"])
        # metadata["tet_material"]: the fields of one TetMaterial, or a list with one per tet body.
        tet_material = sequence.metadata.get("tet_material")
        if tet_material is not None:
            tet_material = (TetMaterial(**tet_material) if isinstance(tet_material, dict)
                            else [TetMaterial(**fields) for fields in tet_material])
        model = cached[1].build(material, physics, tet_material)
        solver_config = self.config.solver if iterations is None else replace(self.config.solver, iterations=iterations)
        solver = SolverLearned(model, self.network, sequence.body_faces.to(self.device),
                               config=solver_config)
        fresh = state is None
        if fresh:
            state = State(sequence.initial_positions.to(self.device), sequence.initial_velocity.to(self.device))
        control = control_at(sequence, state.frame, self.device)
        episode = Episode(sequence, solver, state, control, cloth_contact)
        if fresh:
            self.data_manager.check_start(episode)
        if state.candidate is None:
            self._prepare(episode)
        else:
            # Body geometry is derived from the saved frame, even mid-iteration.
            state.body_contact = (solver.body_query.query(state.positions, control.body_next, control.body_current)
                                  if solver.body_query is not None else None)
        return episode

    def new_episode(self, step, replacing=None):
        config = self.config.train
        static_slot = (replacing.sequence.metadata.get("static_slot", False) if replacing is not None
                       else len(self.episodes) < config.static_body_slots)
        duration = None
        if static_slot:
            duration = config.static_body_durations[int(torch.randint(len(config.static_body_durations), (), generator=self.generator))]
            horizon = 1
        else:
            available = horizons(config, step)
            # Random static conversions occupy their original length tier; dedicated slots do not.
            counts = {h: sum(e.sequence.num_steps // (2 if e.sequence.metadata.get("static_body", False) else 1) == h
                             for e in self.episodes if e is not replacing and not e.sequence.metadata.get("static_slot", False))
                      for h in available}
            available = [h for h in available if counts[h] < config.episode_horizon_slot_caps.get(h, config.environment_slots)]
            if not available:
                raise ValueError("no unlocked episode horizon has room for another slot")
            horizon = available[int(torch.randint(len(available), (), generator=self.generator))]
        subdivisions = config.timestep_subdivisions
        if ((static_slot and config.static_body_unique_timesteps)
                or (not static_slot and horizon in config.unique_timestep_horizons)):
            used = set()
            for episode in self.episodes:
                if episode is replacing:
                    continue
                sequence = episode.sequence
                if sequence.metadata.get("static_slot", False) != static_slot:
                    continue
                if not static_slot and sequence.num_steps // (2 if sequence.metadata.get("static_body", False) else 1) != horizon:
                    continue
                used.add(sequence.dt)
            subdivisions = [n for n in subdivisions if 1 / (30 * n) not in used]
        if config.timestep_range is None:
            index = int(torch.randint(len(subdivisions), (), generator=self.generator)) if len(subdivisions) > 1 else 0
            dt = 1 / (30 * subdivisions[index])
        else:
            low, high = config.timestep_range
            dt = low + (high - low) * float(torch.rand((), generator=self.generator))

        def build(sequence):
            return self._sample_episode(sequence, static_slot, duration)

        return self.data_manager.sample_episode(self.generator, horizon, dt, build)

    def _sample_episode(self, sequence, static_slot, duration):
        config = self.config.train
        sequence = augment(sequence, config, self.generator, self.config.physics.gravity_axis)
        random_static = (not static_slot and config.static_body_probability
                         and float(torch.rand((), generator=self.generator)) < config.static_body_probability)
        if static_slot or random_static:
            steps = max(1, round(duration / sequence.dt)) if static_slot else 2 * sequence.num_steps
            frames = steps + 1
            # Expanded views hold the body and pins without storing a repeated mesh.
            sequence = replace(sequence, body_frames=sequence.body_frames[:1].expand(frames, -1, -1),
                               pin_frames=None if sequence.pin_frames is None else sequence.pin_frames[:1].expand(frames, -1, -1),
                               source_dt=sequence.dt, num_steps=steps,
                               metadata=sequence.metadata | {"static_body": True, "static_slot": static_slot})
        values = {}
        for name, (low, high) in config.material_ranges.items():
            fraction = float(torch.rand((), generator=self.generator))
            if name in config.material_log_uniform:
                values[name] = math.exp(math.log(low) + fraction * math.log(high / low))
            else:
                values[name] = low + fraction * (high - low)
        numbers = None
        if config.stiffness_number_range is not None:
            stiffness, numbers = stiffness_from_numbers(config, self.config.physics, self.generator, sequence, values["density"])
            values.update(stiffness)
        if config.cloth_friction_range is not None:
            low, high = config.cloth_friction_range
            friction = low + (high - low) * float(torch.rand((), generator=self.generator))
            sequence = replace(sequence, metadata=sequence.metadata | {"cloth_friction": friction})
        if config.damping_time_range is not None and (
                config.damping_probability >= 1
                or float(torch.rand((), generator=self.generator)) < config.damping_probability):
            times = []
            for row, (low, high) in enumerate((config.damping_time_range,
                                               config.bending_damping_time_range or config.damping_time_range)):
                if config.damped_number_max is not None and numbers is not None:
                    high = max(low, min(high, config.damped_number_max * sequence.dt / numbers[row]))
                times.append(math.exp(math.log(low) + float(torch.rand((), generator=self.generator)) * math.log(high / low)))
            membrane, bending = times
            values["tri_kd"], values["edge_kd"] = .5 * membrane * values["tri_ke"], bending * values["edge_ke"]
        contact = float(torch.rand((), generator=self.generator)) < config.cloth_contact_probability
        iterations = self.config.solver.iterations
        if sequence.metadata.get("static_body", False) and config.static_body_iterations is not None:
            iterations = config.static_body_iterations
        elif config.iteration_budgets is not None:
            budgets = config.iteration_budgets
            index = int(torch.randint(len(budgets), (), generator=self.generator)) if len(budgets) > 1 else 0
            iterations = budgets[index]
        return self.build_episode(sequence, Material(**values), contact, iterations=iterations)

    def reset(self, index, step):
        self.episodes[index] = self.new_episode(step, self.episodes[index])
        self.resets += 1

    def screen_completed(self, completed, *, selected_count=None):
        return self.data_manager.screen_completed(
            self.episodes,
            completed,
            selected_count=len(completed) if selected_count is None else selected_count,
            max_edge_ratio=self.config.train.max_edge_ratio,
        )

    @torch.no_grad()
    def accept_many(self, completed, step):
        ready, groups = [], {}
        for index, result in completed:
            episode = self.episodes[index]
            episode.solver.accept(episode.state, result)
            if episode.state.iteration == episode.solver.config.iterations:
                ready.append(index)
                groups.setdefault(episode.solver.model.rest.data_ptr(), []).append(index)
        bad, velocities = {}, {}
        checks, checked_indices = [], []
        for indices in groups.values():
            model = self.episodes[indices[0]].solver.model
            positions = torch.stack([self.episodes[i].state.candidate for i in indices])
            previous = torch.stack([self.episodes[i].state.positions for i in indices])
            # The edges of all elements: with tets, every tet edge and no boundary edge twice.
            failed = self.data_manager.failed_after_step(model, positions, self.config.train)
            if failed is not None:
                checks.append(failed)
                checked_indices.extend(indices)
            timesteps = torch.stack([self.episodes[i].solver.timestep for i in indices])[:, None, None]
            velocities.update(zip(indices, (positions - previous) / timesteps))
        if checks:
            bad.update(zip(checked_indices, torch.cat(checks).cpu().tolist()))
        for index in ready:
            episode = self.episodes[index]
            state = episode.state
            if bad.get(index, False):
                self.reset(index, step)
                continue
            state.positions, state.velocity = state.candidate, velocities[index]
            state.candidate = state.inertial = state.collision_snapshot = state.body_contact = None
            state.iteration = 0
            state.frame += 1
            if state.frame == episode.sequence.num_steps:
                self.reset(index, step)
            else:
                episode.control = control_at(episode.sequence, state.frame, self.device)
                self._prepare(episode)

    def checkpoint(self):
        return {
            "resets": self.resets,
            **self.data_manager.checkpoint(),
            "episodes": [episode.checkpoint() for episode in self.episodes],
        }
