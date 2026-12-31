from dataclasses import asdict, dataclass, field, fields, replace
import math
import os
from pathlib import Path

import torch
import yaml

from .sim.model import DEFAULT_MATERIAL_RANGES, Material, PhysicsConfig


@dataclass(frozen=True)
class DataConfig:
    vto_root: str = "../datasets/vto-dataset/dress"
    hood_root: str = "../datasets/hood_data"
    ccraft_root: str = "../datasets/ccraft_data"
    ccraft_garments: list[str] = field(default_factory=list)
    motion_root: str = "../datasets/vto-dataset/motions_dress_shape01_30hz"
    garments: list[str] = field(default_factory=lambda: [
        "tshirt", "dress", "longsleeve", "pants", "shorts", "tank", "tshirt_unzipped"])
    body_shape_range: list[float] = field(default_factory=lambda: [-3.0, 3.0])
    origin_start_probability: float = 0.0
    cloth_transformer_root: str | None = None
    smpl_model: str = "../datasets/SMPL_python_v.1.1.0.zip"
    split: str = "all"
    # Share of the episodes that are deformable unit tests: random cloth pieces with kinematic colliders,
    # clamps and pushers (leco/_src/data/unit_tests.py). 0 keeps the garment-on-body data and its random stream.
    unit_test_probability: float = 0.0
    # Upper bound of the vertices (cloth and solids) of one unit-test scene.
    unit_test_max_vertices: int = 6000
    # Unit tests with tetrahedral solids: random blocks, and the tet meshes (*.npz) of tet_root if it is set.
    unit_test_solids: bool = True
    tet_root: str | None = None
    # Tet meshes with a vertex of more edges than this are not used (cost of the neighbour mean of the network).
    unit_test_max_degree: int = 32
    # Stiffness number of a solid, S = Young's modulus * timestep^2 / (density * L^2), log-uniform; density in kg/m^3.
    unit_test_tet_stiffness_range: list[float] = field(default_factory=lambda: [0.1, 1000.0])
    unit_test_tet_density_range: list[float] = field(default_factory=lambda: [100.0, 1500.0])
    # Damping time of a solid in seconds, log-uniform: damping = time * shear modulus / 2 (every solid has damping).
    unit_test_tet_damping_time_range: list[float] = field(default_factory=lambda: [0.0003, 0.01])
    # Optional bound of the damped stiffness number S * time / timestep; it lowers the top of the damping time.
    unit_test_tet_damped_number_max: float | None = None
    # Folder with grippers.py and the gripper assets (*.npz). Without it the clamps are plates and rods.
    gripper_root: str | None = None
    soma_root: str | None = None

    def __post_init__(self):
        if self.soma_root is not None and (self.tet_root or self.gripper_root or self.ccraft_garments):
            raise ValueError("SOMA v3 cannot mix in legacy meshes or garments")
        if self.split not in {"all", "train", "validation", "test"}:
            raise ValueError("split must be all, train, validation, or test")
        if not 0 <= self.unit_test_probability <= 1:
            raise ValueError("unit_test_probability must lie in [0, 1]")
        if type(self.unit_test_max_vertices) is not int or self.unit_test_max_vertices < 100:
            raise ValueError("unit_test_max_vertices must be an integer of at least 100")
        if not self.garments or len(set(self.garments)) != len(self.garments):
            raise ValueError("garments must be nonempty and unique")
        if len(set(self.ccraft_garments)) != len(self.ccraft_garments):
            raise ValueError("ccraft_garments must be unique")
        if len(self.body_shape_range) != 2 or not all(math.isfinite(v) for v in self.body_shape_range) or not self.body_shape_range[0] < self.body_shape_range[1]:
            raise ValueError("body_shape_range must contain finite increasing bounds")
        if not 0 <= self.origin_start_probability <= 1:
            raise ValueError("origin_start_probability must lie in [0, 1]")


@dataclass(frozen=True)
class NetworkConfig:
    width: int = 96
    neighbor_projection: bool = True
    node_update_input: str = "combined"
    aggregation_layer_norm: bool = True
    mlp_layer_norm: bool = True
    output_layer_norm: bool = True
    scale_layer_norm: bool = True
    depth: int = 1
    share_message_passing: bool = False
    initial_scale: float = 1e-4
    # meter: initial_scale is a length in the units of the scene. edge: a multiple of the mean rest edge length.
    initial_scale_unit: str = "meter"
    scale_mode: str = "global"
    # With scale_mode per_node: how many times the scale features are averaged over the 1-ring.
    scale_context_rings: int = 0
    # learned: the direction head. gradient: minus the normalized current gradient (ablation of the learned direction).
    direction_mode: str = "learned"
    # none: tanh output as is. rms: divided by its RMS over the mesh. node: unit length per vertex.
    direction_normalization: str = "none"
    # mean: neighbour mean (default). none: no neighbour information (context window 0). attention: 1-ring multi-head attention.
    # edge: standard GNN block with edge latents from geometric edge features, summed into the vertices.
    message_passing: str = "mean"
    attention_heads: int = 4
    # Number of earlier iterations whose gradient and update the network reads (1: the last iteration only).
    history_window: int = 1
    use_current_gradient: bool = True
    use_history_gradient: bool = True
    use_history_update: bool = True
    use_gradient_magnitude: bool = False
    use_pin_feature: bool = True
    independent_axes: bool = False
    gradient_normalization: str = "global"
    history_update_normalization: str = "scale"
    node_feature_mode: str = "optimizer"
    feature_material_ranges: dict[str, list[float]] | None = None
    # One step scale for the three axes in place of separate x/y/z scales.
    isotropic_scale: bool = False
    # none: world-frame XYZ features (default). frame: features in a canonical frame of the mesh, built from
    # position moments. basis: inner products in, a sum of the input vectors out. frame and basis make the
    # update follow rigid motions of the scene; both need isotropic_scale. See leco/_src/nn/equivariant.py.
    # local: the baseline network in a frame of each vertex. The frame is the rest frame of the vertex,
    # carried by the best rigid fit of its rest 1-ring to its current 1-ring. The update follows rotations
    # of the scene and of any part of it. See leco/_src/nn/local_frame.py.
    equivariance: str = "none"
    # basis only: add the unit vector of this world axis (use physics.gravity_axis) as a basis vector. The
    # update then follows only rotations about that axis.
    gravity_axis: int | None = None
    # local only: how a vertex reads the vectors of its neighbours. none: only through the mean of the
    # hidden features, as the baseline. mean: also the neighbour mean of the three vectors, in its own
    # frame, as nine more inputs. edge: the input encoder runs on each neighbour's vectors in the frame of
    # the receiving vertex, and the first neighbour mean is over these.
    neighbor_vectors: str = "none"


@dataclass(frozen=True)
class SolverConfig:
    iterations: int = 30
    cuda_graph: bool = True
    inference_dtype: str = "float32"
    reuse_collision_snapshot: bool = False
    dat: bool = True
    dat_mode: str = "reference"
    collision_broad_phase: str = "bvh"
    collision_query_radius: float = 0.02
    dat_gamma: float = 0.85
    collision_detection: str = "pre_post_init"
    collision_detection_interval: int = 1
    collision_rest_exclusion_radius: float = 0.0
    # Inference option for scenes without a body_motion block. The body contact planes of the step slide
    # from the start pose to the end pose over the first `window` iterations (iteration i uses the share
    # min((i + 1) / window, 1)); the remaining iterations see the end pose. One body query per step, as
    # before. None keeps the end pose for the whole step. "half" means ceil(iterations / 2).
    body_interpolation_window: int | str | None = None
    # With a per-node step scale (network.scale_mode: per_node) and incremental DAT: after DAT cuts the
    # update of a vertex, lower the stored step scale of that vertex by the same factor. The network then
    # sees a step scale that matches the move it really made. Used in training and in inference.
    truncated_scale: bool = False

    def body_window(self) -> int:
        window = self.body_interpolation_window
        if window is None:
            return 1
        if window == "half":
            return (self.iterations + 1) // 2
        return min(window, self.iterations)

    def __post_init__(self):
        if type(self.iterations) is not int or self.iterations < 1:
            raise ValueError("iterations must be a positive integer")
        window = self.body_interpolation_window
        if window is not None and window != "half" and (type(window) is not int or window < 1):
            raise ValueError('body_interpolation_window must be a positive integer, "half", or null')
        if self.collision_broad_phase not in {"bvh", "hash_grid"}:
            raise ValueError("collision_broad_phase must be bvh or hash_grid")
        if self.inference_dtype not in {"float32", "float16"}:
            raise ValueError("inference_dtype must be float32 or float16")
        if self.reuse_collision_snapshot and not (self.dat and (
                self.dat_mode == "incremental" or self.collision_detection == "dynamic")):
            raise ValueError("collision snapshot reuse requires DAT with budget refresh")
        if type(self.cuda_graph) is not bool:
            raise ValueError("cuda_graph must be a boolean")
        if type(self.dat) is not bool:
            raise ValueError("dat must be a boolean")
        if not math.isfinite(self.collision_query_radius) or self.collision_query_radius <= 0 or not 0 < self.dat_gamma < 1:
            raise ValueError("invalid solver iterations or DAT settings")
        if self.dat_mode not in {"reference", "incremental"}:
            raise ValueError("dat_mode must be reference or incremental")
        if type(self.truncated_scale) is not bool:
            raise ValueError("truncated_scale must be a boolean")
        if self.truncated_scale and not (self.dat and self.dat_mode == "incremental"):
            raise ValueError("truncated_scale requires dat: true and dat_mode: incremental")
        if self.collision_detection == "dynamic" and not self.dat:
            raise ValueError("dynamic collision detection requires DAT")
        if self.collision_detection not in {"pre_init", "pre_post_init", "iterations", "dynamic"}:
            raise ValueError("collision detection must be pre_init, pre_post_init, iterations, or dynamic")
        if type(self.collision_detection_interval) is not int or self.collision_detection_interval < 1:
            raise ValueError("collision detection interval must be a positive integer")
        if not math.isfinite(self.collision_rest_exclusion_radius) or self.collision_rest_exclusion_radius < 0:
            raise ValueError("collision rest exclusion must be finite and nonnegative")


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 500000
    initial_checkpoint: str | None = None
    environment_slots: int = 256
    sequence_mean_samples: int = 128
    timestep_subdivisions: list[int] = field(default_factory=lambda: [10])
    timestep_range: list[float] | None = None
    unique_timestep_horizons: list[int] = field(default_factory=list)
    iteration_budgets: list[int] | None = None
    static_body_probability: float = 0.0
    static_body_slots: int = 0
    static_body_unique_timesteps: bool = False
    static_body_durations: list[float] = field(default_factory=lambda: [1.0, 2.0, 3.0])
    static_body_iterations: int | None = None
    optimizer: str = "adamw"
    weight_decay: float = 1e-6
    learning_rate_schedule: list = field(default_factory=lambda: [
        {"step": 0, "rate": 1e-5, "interpolation": "linear"},
        {"step": 5000, "rate": 1e-4, "interpolation": "linear"},
        {"step": 500000, "rate": 1e-5, "interpolation": "cosine"},
    ])
    episode_horizons: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32, 64, 128])
    episode_horizon_slot_caps: dict[int, int] = field(default_factory=lambda: {32: 64, 64: 64, 128: 64})
    horizon_unlock_steps: int = 5000
    horizon_max_active: int = 6
    contact_scale_start: float = 1 / 300
    contact_ramp_steps: int = 100000
    cloth_contact_probability: float = 1.0
    material_ranges: dict[str, list[float]] = field(default_factory=lambda: {
        name: list(bounds) for name, bounds in DEFAULT_MATERIAL_RANGES.items()})
    # Material parameters that are sampled log-uniform in their range; the others are sampled uniform.
    material_log_uniform: list[str] = field(default_factory=lambda: ["edge_ke", "tri_kd", "edge_kd"])
    # Optional damping times in seconds (log-uniform; one sample for the membrane and one for bending per episode):
    # tri_kd = time * tri_ke / 2 and edge_kd = time * edge_ke. Each stiffness of one step then grows by 1 + time / timestep.
    damping_time_range: list[float] | None = None
    # Range of the bending damping time. None: the membrane and bending times share damping_time_range.
    bending_damping_time_range: list[float] | None = None
    # Optional bound of the damped stiffness numbers, S * time / timestep and bending number * time / timestep:
    # it lowers the top of the damping time of one episode. Used only with stiffness_number_range.
    damped_number_max: float | None = None
    # Share of the episodes that get the damping of damping_time_range; the others have no damping.
    damping_probability: float = 1.0
    # Optional sampling of the stiffness by its dimensionless number, log-uniform in this range per episode:
    # S = tri_ke * timestep^2 / (density * L^2), with L the mean rest edge length of the mesh. It replaces the
    # ranges of tri_ke, tri_ka and edge_ke. The bending number edge_ke * timestep^2 / (density * L^3) is
    # log-uniform between bending_number_min and S. tri_ka follows from a Poisson ratio, uniform in poisson_range:
    # tri_ka = tri_ke * 2 * ratio / (1 - ratio).
    stiffness_number_range: list[float] | None = None
    # Two physical bounds narrow the range of S for one episode.
    # Soft end: the strain of the mesh under its own weight, gravity * size * density / tri_ke, stays below
    # stiffness_gravity_strain (size = square root of the rest area).
    # Stiff end: S times the start strain (99th percentile of |edge length / rest length - 1|) stays below
    # stiffness_start_load, so a stretched start state does not release an extreme force.
    stiffness_gravity_strain: float = 1.0
    stiffness_start_load: float = 10.0
    bending_number_min: float = 1e-5
    poisson_range: list[float] = field(default_factory=lambda: [0.2, 0.6])
    # Optional friction coefficient of cloth-cloth contacts, uniform in this range per episode. Without it
    # cloth-cloth contacts use the material friction coefficient (physics.cloth_friction_coefficient).
    cloth_friction_range: list[float] | None = None
    free_fall_probability: float = 0.02
    free_fall_height: list[float] = field(default_factory=lambda: [1.0, 3.0])
    free_fall_horizontal_radius: float = 0.2
    tilt_probability: float = 0.2
    tilt_max_degrees: float = 45.0
    max_edge_ratio: float = 4.0
    max_bad_edge_fraction: float = 0.05
    log_every: int = 100
    save_every: int = 10000

    def __post_init__(self):
        for name in ("steps", "environment_slots", "sequence_mean_samples", "log_every", "save_every", "horizon_max_active"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("horizon_unlock_steps", "contact_ramp_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if (not self.timestep_subdivisions
                or any(type(n) is not int or n < 1 for n in self.timestep_subdivisions)
                or len(set(self.timestep_subdivisions)) != len(self.timestep_subdivisions)):
            raise ValueError("timestep subdivisions must be unique positive integers")
        if self.timestep_range is not None:
            bounds = self.timestep_range
            if len(bounds) != 2 or not 0 < bounds[0] < bounds[1] < math.inf:
                raise ValueError("timestep_range needs two increasing positive finite bounds in seconds")
            if self.unique_timestep_horizons or (self.static_body_slots and self.static_body_unique_timesteps):
                raise ValueError("discrete timestep uniqueness is incompatible with a continuous timestep range")
        if self.iteration_budgets is not None and (
                not self.iteration_budgets
                or any(type(n) is not int or n < 1 for n in self.iteration_budgets)
                or len(set(self.iteration_budgets)) != len(self.iteration_budgets)):
            raise ValueError("iteration budgets must be unique positive integers")
        if self.static_body_iterations is not None and (
                type(self.static_body_iterations) is not int or self.static_body_iterations < 1):
            raise ValueError("static_body_iterations must be a positive integer")
        if type(self.static_body_slots) is not int or not 0 <= self.static_body_slots <= self.environment_slots:
            raise ValueError("static_body_slots must lie between zero and environment_slots")
        if type(self.static_body_unique_timesteps) is not bool:
            raise ValueError("static_body_unique_timesteps must be a boolean")
        if self.static_body_unique_timesteps and self.static_body_slots > len(self.timestep_subdivisions):
            raise ValueError("distinct static timesteps require at least one subdivision per static slot")
        if self.static_body_slots and self.static_body_probability:
            raise ValueError("dedicated static slots and random static conversion are mutually exclusive")
        if not self.static_body_durations or any(not math.isfinite(t) or t <= 0 for t in self.static_body_durations):
            raise ValueError("static body durations must be finite positive seconds")
        if self.optimizer not in {"adamw", "muon"}:
            raise ValueError("optimizer must be adamw or muon")
        if self.sequence_mean_samples > self.environment_slots:
            raise ValueError("sequence_mean_samples must not exceed environment_slots")
        if not math.isfinite(self.max_edge_ratio) or self.max_edge_ratio <= 0:
            raise ValueError("max_edge_ratio must be finite and positive")
        for name in ("weight_decay", "free_fall_horizontal_radius", "tilt_max_degrees"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not self.episode_horizons or any(type(h) is not int or h < 1 for h in self.episode_horizons):
            raise ValueError("episode horizons must be positive integers")
        if sorted(set(self.episode_horizons)) != self.episode_horizons:
            raise ValueError("episode horizons must be strictly increasing")
        if any(type(h) is not int or h < 1 or type(cap) is not int or cap < 0
               for h, cap in self.episode_horizon_slot_caps.items()):
            raise ValueError("horizon slot caps require positive integer horizons and nonnegative integer capacities")
        if (any(type(h) is not int or h not in self.episode_horizons for h in self.unique_timestep_horizons)
                or len(set(self.unique_timestep_horizons)) != len(self.unique_timestep_horizons)):
            raise ValueError("unique_timestep_horizons must select distinct episode horizons")
        motion_slots = self.environment_slots - self.static_body_slots
        if any(min(self.episode_horizon_slot_caps.get(h, motion_slots), motion_slots) > len(self.timestep_subdivisions)
               for h in self.unique_timestep_horizons):
            raise ValueError("distinct horizon timesteps require enough subdivisions for the horizon slot cap")
        for name, low in (("stiffness_number_range", 0.0), ("cloth_friction_range", -1e-30), ("poisson_range", 0.0)):
            bounds = getattr(self, name)
            if bounds is not None and (len(bounds) != 2 or not all(math.isfinite(x) for x in bounds)
                                       or not low < bounds[0] < bounds[1]):
                raise ValueError(f"{name} must contain finite ordered bounds")
        if self.poisson_range[1] >= 1:
            raise ValueError("poisson_range must stay below 1")
        for name in ("bending_number_min", "stiffness_gravity_strain", "stiffness_start_load"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.stiffness_number_range is not None and self.bending_number_min >= self.stiffness_number_range[0]:
            raise ValueError("bending_number_min must lie below the stiffness number range")
        for name in ("static_body_probability", "cloth_contact_probability", "free_fall_probability", "tilt_probability",
                     "max_bad_edge_fraction", "damping_probability"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")
        if (len(self.free_fall_height) != 2 or not all(math.isfinite(x) for x in self.free_fall_height)
                or not 0 <= self.free_fall_height[0] <= self.free_fall_height[1]):
            raise ValueError("free_fall_height must contain finite ordered nonnegative bounds")
        # The two damping values are optional: without a range they keep the value 0 (no damping).
        optional = {"tri_kd", "edge_kd"}
        if set(self.material_ranges) - optional != {f.name for f in fields(Material)} - optional:
            raise ValueError("material_ranges must specify all five material parameters")
        for name, bounds in self.material_ranges.items():
            if len(bounds) != 2 or not all(math.isfinite(x) for x in bounds) or not 0 < bounds[0] < bounds[1]:
                raise ValueError(f"invalid material range: {name}")
        if set(self.material_log_uniform) - {f.name for f in fields(Material)}:
            raise ValueError("material_log_uniform must name material parameters")
        if self.damping_time_range is not None:
            bounds = self.damping_time_range
            if len(bounds) != 2 or not all(math.isfinite(x) for x in bounds) or not 0 < bounds[0] < bounds[1]:
                raise ValueError("damping_time_range must contain finite ordered positive bounds")
            if optional & set(self.material_ranges):
                raise ValueError("damping_time_range and a range for tri_kd or edge_kd are mutually exclusive")
        if self.bending_damping_time_range is not None:
            bounds = self.bending_damping_time_range
            if (self.damping_time_range is None or len(bounds) != 2 or not all(math.isfinite(x) for x in bounds)
                    or not 0 < bounds[0] < bounds[1]):
                raise ValueError("bending_damping_time_range needs damping_time_range and finite ordered positive bounds")
        if self.damped_number_max is not None and not (math.isfinite(self.damped_number_max) and self.damped_number_max > 0):
            raise ValueError("damped_number_max must be finite and positive")
        nodes = self.learning_rate_schedule
        if not nodes:
            raise ValueError("learning rate schedule must not be empty")
        for index, node in enumerate(nodes):
            if (set(node) != {"step", "rate", "interpolation"}
                    or type(node["step"]) is not int or node["step"] < 0
                    or not math.isfinite(node["rate"]) or node["rate"] <= 0
                    or node["interpolation"] not in {"linear", "cosine"}
                    or (index and node["step"] <= nodes[index - 1]["step"])):
                raise ValueError("invalid learning rate schedule")
        if nodes[0]["step"] != 0:
            raise ValueError("learning rate schedule must start at step zero")
        if not 0 < self.contact_scale_start <= 1:
            raise ValueError("contact scale must lie in (0, 1]")
        ends = range(1, len(self.episode_horizons) + 1) if self.horizon_unlock_steps else [len(self.episode_horizons)]
        for end in ends:
            active = self.episode_horizons[max(0, end - self.horizon_max_active):end] if self.horizon_unlock_steps else self.episode_horizons
            if sum(self.episode_horizon_slot_caps.get(h, self.environment_slots) for h in active) < self.environment_slots - self.static_body_slots:
                raise ValueError("horizon slot caps cannot fill the training pool")


@dataclass(frozen=True)
class Config:
    seed: int = 317
    data: DataConfig = field(default_factory=DataConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    material: Material = field(default_factory=Material)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self):
        if self.train.timestep_range and self.data.soma_root is None and self.data.unit_test_probability < 1:
            raise ValueError("Continuous garment timesteps require SOMA v3")
        if self.network.gravity_axis is not None and self.network.gravity_axis != self.physics.gravity_axis:
            raise ValueError("network.gravity_axis must equal physics.gravity_axis")

    def to_dict(self) -> dict:
        return asdict(self)


def _data_path(folder: Path, value: str) -> Path:
    """A data path of a config file: relative to the file, or under ``NEDO_DATASETS`` if that is set.

    The configs name their data as ``<some prefix>/datasets/<name>``. With the environment variable
    ``NEDO_DATASETS`` set, the part after ``datasets/`` is looked up in that folder instead, so one
    config works on machines that keep the data sets elsewhere.
    """
    root = os.environ.get("NEDO_DATASETS")
    parts = Path(value).parts
    if root and "datasets" in parts:
        return Path(root).joinpath(*parts[len(parts) - parts[::-1].index("datasets"):]).resolve()
    return (folder / value).resolve()


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError("configuration must be a mapping")
    sections = {"data": DataConfig, "network": NetworkConfig, "material": Material,
                "physics": PhysicsConfig, "solver": SolverConfig, "train": TrainConfig}
    unknown = set(raw) - {"seed", *sections}
    if unknown:
        raise ValueError(f"unknown configuration sections: {sorted(unknown)}")
    values = {name: cls(**raw.get(name, {})) for name, cls in sections.items()}
    paths = {}
    for name in ("vto_root", "cloth_transformer_root", "smpl_model", "hood_root", "ccraft_root", "motion_root",
                 "tet_root", "gripper_root", "soma_root"):
        value = getattr(values["data"], name)
        if value is not None:
            paths[name] = str(_data_path(path.parent, value))
    values["data"] = replace(values["data"], **paths)
    training = values["train"]
    if training.initial_checkpoint is not None:
        values["train"] = replace(training, initial_checkpoint=str((path.parent / training.initial_checkpoint).resolve()))
    return Config(seed=raw.get("seed", 317), **values)


def resolve_device() -> torch.device:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("LeCO requires exactly one visible CUDA GPU; select it with CUDA_VISIBLE_DEVICES")
    return torch.device("cuda:0")
