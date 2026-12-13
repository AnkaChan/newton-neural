from dataclasses import dataclass
import math

import torch


DEFAULT_MATERIAL_RANGES = {
    "density": (0.0434, 0.7),
    "tri_ke": (7, 30),
    "tri_ka": (2, 44),
    "edge_ke": (1e-6, 0.05),
    "friction_coefficient": (0.1, 2.0),
}


@dataclass(frozen=True)
class Material:
    density: float = 0.2
    # Membrane Lame coefficients in N/m, with thickness already included.
    tri_ke: float = 10.0
    tri_ka: float = 20.0
    # Bending energy is 0.5 * edge_ke * rest_edge_length * angle**2.
    edge_ke: float = 1e-3
    friction_coefficient: float = 0.6
    # Damping of the Newton VBD cloth model, on the change of the membrane metric C = F^T F and of the hinge
    # angle in one step. Energies: rest area * tri_kd / (2 * timestep) * |C - C_start|^2 and
    # rest edge length * edge_kd / (2 * timestep) * (angle - angle_start)^2. Zero is off.
    tri_kd: float = 0.0
    edge_kd: float = 0.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.density == 0 or self.tri_ke == 0 or self.edge_ke == 0:
            raise ValueError("density, tri_ke, and edge_ke must be positive")


@dataclass(frozen=True)
class TetMaterial:
    """Volumetric solid of the stable Neo-Hookean tets, with the parameters of Newton's soft meshes.

    Density in kg/m^3, Young's modulus in Pa. `lame` gives the Lame pair (k_mu, k_lambda) that Newton takes.
    `damping` is Newton's k_damp in Pa s: it acts on the change of the metric C = F^T F in one step, with the
    energy rest volume * damping / (2 * timestep) * |C - C_start|^2. Zero is off.
    """

    density: float = 1000.0
    young_modulus: float = 1e5
    poisson_ratio: float = 0.4
    damping: float = 0.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.density == 0 or self.young_modulus == 0 or self.poisson_ratio >= 0.5:
            raise ValueError("density and young_modulus must be positive; poisson_ratio must be below 0.5")

    @property
    def lame(self) -> tuple[float, float]:
        mu = self.young_modulus / (2 * (1 + self.poisson_ratio))
        return mu, self.young_modulus * self.poisson_ratio / ((1 + self.poisson_ratio) * (1 - 2 * self.poisson_ratio))



@dataclass(frozen=True)
class PhysicsConfig:
    timestep: float = 1 / 300
    gravity: float = 9.81
    gravity_axis: int = 1
    # Contact stiffnesses are effective pair values in N/m.
    body_contact_radius: float = 0.002
    body_contact_stiffness: float = 1000.0
    body_contact_potential: str = "barrier"
    body_contact_min_distance: float = 0.0005
    cloth_contact_radius: float = 0.002
    cloth_contact_stiffness: float = 1000.0
    cloth_contact_potential: str = "barrier"
    # None uses the material friction coefficient for both contact types.
    cloth_friction_coefficient: float | None = None
    friction_smoothing_velocity: float = 0.01
    edge_parallel_epsilon: float = 1e-5
    topological_filter_rings: int = 2
    vertex_contact_buffer_size: int | None = 64
    edge_contact_buffer_size: int | None = 128
    # Inference option: store each edge-edge candidate once (first edge id < second edge id) and apply
    # its force to both edges. The default keeps one record per direction. Needs unbounded edge buffers.
    undirected_edge_contacts: bool = False

    def __post_init__(self):
        for name, value in vars(self).items():
            if name in ("body_contact_potential", "cloth_contact_potential"):
                if value not in ("barrier", "cubic"):
                    raise ValueError(f"{name} must be barrier or cubic")
                continue
            if name in ("vertex_contact_buffer_size", "edge_contact_buffer_size", "cloth_friction_coefficient") and value is None:
                continue
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("timestep", "body_contact_radius", "body_contact_min_distance", "cloth_contact_radius", "friction_smoothing_velocity"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.body_contact_min_distance > self.body_contact_radius / 2:
            raise ValueError("body_contact_min_distance must not exceed half the body contact radius")
        if type(self.gravity_axis) is not int or self.gravity_axis not in (0, 1, 2):
            raise ValueError("gravity_axis must be 0, 1, or 2")
        if type(self.topological_filter_rings) is not int or self.topological_filter_rings < 1:
            raise ValueError("topological_filter_rings must be a positive integer")
        for name in ("vertex_contact_buffer_size", "edge_contact_buffer_size"):
            if getattr(self, name) is not None and (type(getattr(self, name)) is not int or getattr(self, name) < 1):
                raise ValueError(f"{name} must be a positive integer or null")
        if type(self.undirected_edge_contacts) is not bool:
            raise ValueError("undirected_edge_contacts must be a boolean")
        if self.undirected_edge_contacts and self.edge_contact_buffer_size is not None:
            # A row cap can keep only one direction of a pair; the filter below would then lose the pair.
            raise ValueError("undirected_edge_contacts needs edge_contact_buffer_size: null")


@dataclass
class Model:
    """Read-only geometry may be shared; material weights belong to each model."""

    rest: torch.Tensor
    faces: torch.Tensor
    edges: torch.Tensor
    bending_indices: torch.Tensor
    bending_weight: torch.Tensor
    dm_inverse: torch.Tensor
    face_area: torch.Tensor
    vertex_mass: torch.Tensor
    rest_edge_length: torch.Tensor
    pinned: torch.Tensor
    vertex_triangle_filter: torch.Tensor
    edge_edge_filter: torch.Tensor
    material: Material
    config: PhysicsConfig
    # Tetrahedral bodies, None without tets. The vertices of cloth and tets share one array. `faces` and
    # `edges` are the contact surface: the cloth triangles, then the boundary triangles of the tets with
    # zero `face_area`, so they have contact but no membrane energy. Bending is on the cloth only.
    tets: torch.Tensor | None = None
    tet_dm_inverse: torch.Tensor | None = None
    # Per tet (k_mu, k_lambda, k_damp): the Lame pair and the damping, as Newton's tet_materials.
    tet_materials: torch.Tensor | None = None
    # Edges of all elements (cloth triangles and tets, interior edges too) with their rest lengths: the
    # graph of the network and the edge-ratio guard. None: `edges`.
    element_edges: torch.Tensor | None = None
    element_edge_length: torch.Tensor | None = None
    # Vertex counts of the deformable objects (the cloth, then each tet body), which are consecutive vertex
    # ranges. An object is one normalisation group of the network. None: the whole mesh is one object.
    object_sizes: tuple[int, ...] | None = None

    def graph_edges(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Element edges [M, 2] and their rest lengths [M]."""
        if self.element_edges is None:
            return self.edges, self.rest_edge_length
        return self.element_edges, self.element_edge_length

    def edge_ratios(self, positions: torch.Tensor) -> torch.Tensor:
        edges, rest_length = self.graph_edges()
        return (positions[..., edges[:, 1], :] - positions[..., edges[:, 0], :]).norm(dim=-1) / rest_length
