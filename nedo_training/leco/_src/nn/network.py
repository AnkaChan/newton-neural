import math

import torch
from torch import nn

from ..sim.state import History
from .equivariant import basis_invariants, bounded, moment_frame, norm_clip, packed_moment_frame
from .features import MeshGraph, edge_features, node_features, soft_clip
from .gnn import AttentionGraphBlock, EdgeGraphBlock, MeanGraphBlock
from .kernels import csr_mean
from .cloth_state import ClothStateFeatures


# Output direction normalization (ablation): a direction below this size is divided by the floor, not by itself.
# rms: the direction field of a mesh has unit RMS, so the step scale alone sets the step size.
# node: every vertex has a unit direction, so only the step scale sets how far a vertex moves.
DIRECTION_FLOOR = 1.0e-4


class NormalizeBackward(torch.autograd.Function):
    """Normalize each graph's backward signal so small late-iteration gradients
    do not reduce its training weight. Forward values are unchanged.
    """

    @staticmethod
    def forward(ctx, value: torch.Tensor) -> torch.Tensor:
        return value

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        dims = tuple(range(1, gradient.ndim))
        peak = gradient.abs().amax(dim=dims, keepdim=True)
        scaled = gradient / torch.where(peak > 0, peak, torch.ones_like(peak))
        norm = scaled.square().sum(dim=dims, keepdim=True).sqrt()
        return (scaled / torch.where(norm > 0, norm, torch.ones_like(norm)),)


class NormalizePackedBackward(torch.autograd.Function):
    """Normalize disjoint graphs without padding differently sized meshes."""

    @staticmethod
    def forward(ctx, value, lengths, node_ids):
        ctx.save_for_backward(lengths, node_ids)
        return value

    @staticmethod
    def backward(ctx, gradient):
        lengths, node_ids = ctx.saved_tensors
        peak = torch.segment_reduce(gradient.abs().amax(-1), "max", lengths=lengths, unsafe=True)
        scaled = gradient / torch.where(peak > 0, peak, 1.)[node_ids, None]
        norm = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True).sqrt()
        return scaled / torch.where(norm > 0, norm, 1.)[node_ids, None], None, None


class LearnedOptimizer(nn.Module):
    """Trajectory history is supplied by the caller, never stored in the network."""

    def __init__(self, width: int = 96, depth: int = 1, initial_scale: float = 1e-4,
                 use_current_gradient: bool = True,
                 use_history_gradient: bool = True,
                 use_history_update: bool = True,
                 use_gradient_magnitude: bool = False,
                 use_pin_feature: bool = True,
                 independent_axes: bool = False,
                 gradient_normalization: str = "global",
                 history_update_normalization: str = "scale",
                 node_feature_mode: str = "optimizer",
                 neighbor_projection: bool = True,
                 node_update_input: str = "combined",
                 aggregation_layer_norm: bool = True,
                 mlp_layer_norm: bool = True,
                 output_layer_norm: bool = True,
                 scale_layer_norm: bool = True,
                 share_message_passing: bool = False,
                 scale_mode: str = "global",
                 scale_context_rings: int = 0,
                 direction_mode: str = "learned",
                 direction_normalization: str = "none",
                 message_passing: str = "mean",
                 attention_heads: int = 4,
                 feature_material_ranges: dict | None = None,
                 isotropic_scale: bool = False,
                 equivariance: str = "none",
                 gravity_axis: int | None = None,
                 neighbor_vectors: str = "none",
                 initial_scale_unit: str = "meter",
                 history_window: int = 1):
        super().__init__()
        if any(type(value) is not int or value < 1 for value in (width, depth)):
            raise ValueError("width and depth must be positive integers")
        if not math.isfinite(initial_scale) or initial_scale <= 0:
            raise ValueError("initial_scale must be finite and positive")
        if initial_scale_unit not in ("meter", "edge"):
            raise ValueError("initial_scale_unit must be meter or edge")
        if any(type(value) is not bool for value in (use_current_gradient, use_history_gradient, use_history_update,
                                                   use_gradient_magnitude, use_pin_feature,
                                                   aggregation_layer_norm, mlp_layer_norm,
                                                   output_layer_norm, scale_layer_norm,
                                                   share_message_passing, isotropic_scale)):
            raise ValueError("feature switches must be booleans")
        if gradient_normalization not in {"global", "per_axis", "per_node", "asinh"}:
            raise ValueError("gradient_normalization must be global, per_axis, per_node or asinh")
        if history_update_normalization not in {"scale", "rms"}:
            raise ValueError("history_update_normalization must be scale or rms")
        if node_feature_mode not in {"optimizer", "cloth_state", "combined"}:
            raise ValueError("node_feature_mode must be optimizer, cloth_state or combined")
        if scale_mode not in {"global", "per_node", "per_iteration", "none"}:
            raise ValueError("unknown scale_mode")
        if type(scale_context_rings) is not int or scale_context_rings < 0:
            raise ValueError("scale_context_rings must be a nonnegative integer")
        if scale_context_rings and scale_mode != "per_node":
            raise ValueError("scale_context_rings requires scale_mode: per_node")
        if independent_axes and (node_feature_mode != "optimizer" or use_gradient_magnitude or use_pin_feature
                                 or gradient_normalization != "per_axis"):
            raise ValueError("independent_axes requires optimizer vectors, per_axis gradients, and no scalar features")
        self.independent_axes = independent_axes
        self.scale_mode = scale_mode
        # Per-node scale only: the scale head reads features that were averaged this many times over each
        # vertex and its direct neighbours. The input of a vertex then covers its k-ring. 0 is the plain
        # per-node scale; a large value approaches the global scale, which reads the mean over the mesh.
        self.scale_context_rings = scale_context_rings
        if direction_mode not in ("learned", "gradient"):
            raise ValueError("direction_mode must be learned or gradient")
        if direction_mode == "gradient" and (not use_current_gradient or independent_axes or node_feature_mode != "optimizer"
                                             or scale_mode == "none"):
            raise ValueError("direction_mode: gradient needs the current gradient input, the optimizer features and a step scale")
        self.direction_mode = direction_mode
        if direction_normalization not in ("none", "rms", "node"):
            raise ValueError("direction_normalization must be none, rms, or node")
        if direction_normalization != "none" and (scale_mode == "none" or independent_axes):
            raise ValueError("direction_normalization needs a step scale and joint XYZ output")
        self.direction_normalization = direction_normalization
        if message_passing not in ("mean", "none", "attention", "edge"):
            raise ValueError("message_passing must be mean, none, attention, or edge")
        if message_passing == "edge" and independent_axes:
            raise ValueError("message_passing: edge needs joint XYZ features")
        if message_passing != "mean" and (not neighbor_projection or node_update_input != "combined"):
            raise ValueError("message_passing: none and attention need neighbor_projection: true and node_update_input: combined")
        self.message_passing = message_passing
        if isotropic_scale and (scale_mode not in ("global", "per_node") or independent_axes):
            raise ValueError("isotropic_scale needs scale_mode global or per_node and joint XYZ output")
        if equivariance not in ("none", "frame", "basis", "local"):
            raise ValueError("equivariance must be none, frame, basis, or local")
        if equivariance == "local" and not (
                node_feature_mode == "optimizer" and not independent_axes
                and use_current_gradient and use_history_gradient and use_history_update
                and gradient_normalization != "per_axis" and history_update_normalization == "scale"
                and direction_mode == "learned" and direction_normalization == "none" and message_passing != "edge"):
            raise ValueError("equivariance: local needs the three optimizer vectors, no per-axis normalization, "
                             "the scale-normalized last update, the learned direction without normalization, "
                             "and no edge messages")
        if neighbor_vectors not in ("none", "mean", "edge"):
            raise ValueError("neighbor_vectors must be none, mean, or edge")
        if neighbor_vectors != "none" and equivariance != "local":
            raise ValueError("neighbor_vectors needs equivariance: local")
        if neighbor_vectors == "edge" and message_passing != "mean":
            raise ValueError("neighbor_vectors: edge needs message_passing: mean")
        if equivariance in ("frame", "basis") and not (
                isotropic_scale and node_feature_mode == "optimizer" and not independent_axes
                and use_current_gradient and use_history_gradient and use_history_update
                and not use_gradient_magnitude and not use_pin_feature
                and gradient_normalization != "per_axis" and history_update_normalization == "scale"
                and direction_mode == "learned" and direction_normalization == "none" and message_passing != "edge"):
            raise ValueError("equivariance needs isotropic_scale, the three optimizer vectors and no other input, "
                             "no per-axis normalization, the learned direction without normalization, and no edge messages")
        if gravity_axis is not None and (equivariance != "basis" or type(gravity_axis) is not int or gravity_axis not in (0, 1, 2)):
            raise ValueError("gravity_axis needs equivariance: basis and must be 0, 1, 2 or null")
        if type(history_window) is not int or history_window < 1:
            raise ValueError("history_window must be a positive integer")
        if history_window > 1 and (node_feature_mode == "cloth_state" or not (use_history_gradient or use_history_update)):
            raise ValueError("history_window > 1 needs the optimizer features with a history input")
        if history_window > 1 and (equivariance in ("frame", "basis") or independent_axes):
            raise ValueError("history_window > 1 is not built for equivariance frame or basis, or independent_axes")
        # Number of earlier iterations whose gradient and update the network reads. 1 is the last iteration only.
        self.history_window = history_window
        # World vectors among the node channels: the current gradient and history_window (gradient, update) pairs.
        self.vector_inputs = use_current_gradient + history_window * (use_history_gradient + use_history_update)
        self.equivariance = equivariance
        # The frame is built from the positions; the standard GNN block reads edge vectors.
        self.needs_positions = message_passing == "edge" or equivariance == "frame"
        # local: the caller gives the per-vertex frames (local_frame.local_frames) as the input `frames`.
        # The network is the baseline in frame coordinates: its three step scales act along the two
        # tangents and the normal. neighbor_vectors gives a vertex the vectors of its neighbours in its own
        # frame: mean adds the neighbour mean of the three vectors as inputs; edge encodes the vectors of
        # each neighbour in the frame of the receiving vertex and uses these in the first neighbour mean.
        self.needs_frames = equivariance == "local"
        self.neighbor_vectors = neighbor_vectors
        # What the feature functions do with the last update; local divides it by the scales in frame coordinates.
        self.feature_update_normalization = "none" if equivariance == "local" else history_update_normalization
        self.initial_scale = initial_scale
        # edge: initial_scale is a multiple of the mean rest edge length of the mesh, so it has no unit.
        self.initial_scale_unit = initial_scale_unit
        self.use_current_gradient = use_current_gradient
        self.use_history_gradient = use_history_gradient
        self.use_history_update = use_history_update
        self.use_gradient_magnitude = use_gradient_magnitude
        self.use_pin_feature = use_pin_feature
        self.gradient_normalization = gradient_normalization
        self.history_update_normalization = history_update_normalization
        self.node_feature_mode = node_feature_mode
        self.scale_layer_norm = scale_layer_norm
        self.depth = depth
        self.share_message_passing = share_message_passing
        self.state_features = (ClothStateFeatures(feature_material_ranges)
                               if node_feature_mode != "optimizer" else None)
        input_features = 3 * self.vector_inputs + use_gradient_magnitude + use_pin_feature
        if node_feature_mode == "cloth_state":
            input_features = 12
        elif node_feature_mode == "combined":
            input_features += 12
        if independent_axes:
            input_features //= 3
        output_features = 1 if independent_axes else 3
        scale_features = 1 if independent_axes or isotropic_scale else 3
        self.register_buffer("up", None, persistent=False)
        if equivariance == "basis":
            # Basis of a vertex: its three vectors, the neighbour means of the three, and with gravity_axis the
            # unit vector of that world axis. Inputs are their inner products, outputs one coefficient each.
            first, second = torch.triu_indices(6, 6, offset=1)
            self.register_buffer("pair_first", first, persistent=False)
            self.register_buffer("pair_second", second, persistent=False)
            if gravity_axis is not None:
                self.up = torch.eye(3)[gravity_axis]
            input_features = 6 + len(first) + 6 * (gravity_axis is not None)
            output_features = 6 + (gravity_axis is not None)
        if neighbor_vectors == "mean":
            input_features += 3 * self.vector_inputs
        self.input_encoder = nn.Sequential(nn.Linear(input_features, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(
            AttentionGraphBlock(width, attention_heads, aggregation_layer_norm, mlp_layer_norm) if message_passing == "attention"
            else EdgeGraphBlock(width, aggregation_layer_norm, mlp_layer_norm) if message_passing == "edge"
            else MeanGraphBlock(width, neighbor_projection, node_update_input,
                                aggregation_layer_norm, mlp_layer_norm, aggregate=message_passing == "mean")
            for _ in range(1 if share_message_passing else depth))
        # Edge encoder of the standard GNN block: 5 geometric channels per edge (see features.edge_features).
        self.edge_encoder = (nn.Sequential(nn.Linear(5, width), nn.SiLU(), nn.Linear(width, width))
                             if message_passing == "edge" else None)
        self.output_norm = nn.LayerNorm(width) if output_layer_norm else nn.Identity()
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, output_features))
        self.scale_head = (None if scale_mode == "none" else
                           nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, scale_features)))
        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)
        if self.scale_head is not None:
            nn.init.zeros_(self.scale_head[-1].weight)
            nn.init.constant_(self.scale_head[-1].bias,
                              0. if scale_mode == "per_iteration" else math.log(3.0))

    def forward(
        self, *, gradient: torch.Tensor, history: History,
        pinned: torch.Tensor, graph: MeshGraph,
        state_features: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        frames: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, History]:
        batch, vertices, _ = gradient.shape
        if self.node_feature_mode != "cloth_state":
            features, raw_gradient = node_features(
                gradient=gradient, history=history, pinned=pinned,
                use_current_gradient=self.use_current_gradient,
                use_history_gradient=self.use_history_gradient,
                use_history_update=self.use_history_update,
                use_gradient_magnitude=self.use_gradient_magnitude,
                use_pin_feature=self.use_pin_feature,
                gradient_normalization=self.gradient_normalization,
                history_update_normalization=self.feature_update_normalization,
                clip=self.equivariance == "none")
            if self.node_feature_mode == "combined":
                features = torch.cat((features, state_features), -1)
        else:
            features = state_features
            raw_gradient = gradient.detach().masked_fill(pinned[None, :, None], 0)
        frame = (moment_frame(positions)[:, None].expand(batch, vertices, 3, 3).flatten(0, 1)
                 if self.equivariance == "frame" else None)
        local = None
        if self.equivariance == "local":
            scale = history.log_scale.exp().clamp_min(torch.finfo(history.log_scale.dtype).tiny)
            local = (frames.flatten(0, 1), scale.expand(batch, vertices, 3).flatten(0, 1))
        hidden, direction = self.encode(features.flatten(0, 1), graph,
                                        None if positions is None else positions.flatten(0, 1), frame, local)
        hidden = hidden.reshape(batch, vertices, *hidden.shape[1:])
        direction = direction.reshape(batch, vertices, 3)
        if self.direction_normalization == "rms":
            # The floor is applied before the square root: sqrt has no finite gradient at zero, and training starts from a zero direction.
            direction = direction / direction.square().mean(dim=(1, 2), keepdim=True).clamp_min(DIRECTION_FLOOR ** 2).sqrt()
        elif self.direction_normalization == "node":
            direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(DIRECTION_FLOOR)
        direction = NormalizeBackward.apply(direction)
        if self.scale_mode == "none":
            log_scale = torch.full_like(history.log_scale, math.log(self.initial_scale))
            update = direction.to(history.log_scale.dtype)
        else:
            if self.scale_mode == "per_node":
                scale_input = self.scale_context(hidden.flatten(0, 1), graph).reshape_as(hidden)
            else:
                scale_input = hidden.mean(dim=1, keepdim=True)
            controller = self.scale_controller(scale_input)
            log_scale = self.accumulate_scale(NormalizeBackward.apply(controller), history.log_scale)
            update = log_scale.exp() * direction
        update = self.to_world(update, frames)
        return update, History(raw_gradient, update, log_scale, history.shifted())

    def to_world(self, update, frames):
        """local: the update is in frame coordinates (two tangents, normal); rotate it into the world."""
        if self.equivariance != "local":
            return update
        # F d as a sum of elementwise products: a batched 3x3 matmul is a separate, slower kernel.
        return (frames.to(update.dtype) * update.unsqueeze(-2)).sum(-1)

    def local_vectors(self, vectors, frames, update_scale):
        """World vectors [rows, V, 3] as clipped frame coordinates [rows, 3 V].

        The vectors are the current gradient, the last gradient, the last update and, with history_window
        K > 1, the K - 1 older (gradient, update) pairs: V = 1 + 2 K.
        The coordinates do not change when the scene is rotated, so each update is divided by the three
        step scales and all are clipped per coordinate, as the baseline does in world coordinates.
        """
        # Row k of the result is F^T v_k, written as a sum of elementwise products (see to_world).
        local = (vectors.unsqueeze(-1) * frames.to(vectors.dtype).unsqueeze(1)).sum(2)
        scale = update_scale[:, None].to(vectors.dtype)
        # The updates are the vectors 2, 4, 6, ...: the last update, then the update of each older pair.
        parts = [local[:, :2]]
        for index in range(2, local.shape[1], 2):
            parts += [local[:, index:index + 1] / scale, local[:, index + 1:index + 2]]
        return soft_clip(torch.cat(parts, 1)).flatten(1)

    def encode(self, features, graph, positions=None, frame=None, local=None):
        if self.state_features is not None:
            # Only the trailing cloth-state channels use accumulated statistics.
            state = self.state_features(features[:, -12:])
            features = (state if self.node_feature_mode == "cloth_state"
                        else torch.cat((features[:, :-12], state), -1))
        # Ablation of the learned direction: the first three channels are the current gradient divided by its RMS.
        descent = -torch.tanh(features[:, :3]) if self.direction_mode == "gradient" else None
        if self.equivariance == "frame":
            # Coordinates of the three vectors in the canonical frame of the mesh. They do not change when
            # the scene is rotated, so the per-coordinate clip and the trunk are those of the baseline.
            features = soft_clip(features.unflatten(1, (3, 3)) @ frame).flatten(1)
        elif self.equivariance == "basis":
            own = norm_clip(features.unflatten(1, (3, 3)))
            mean = csr_mean(own.flatten(1).contiguous(), graph.edges[0], graph.row_ptr,
                            graph.max_degree).unflatten(1, (3, 3))
            basis = torch.cat((own, mean), 1)
            up = None if self.up is None else self.up.to(basis.dtype)
            features = basis_invariants(basis, self.pair_first, self.pair_second, up)
        messages = None
        if self.equivariance == "local":
            frames, update_scale = local
            count = self.vector_inputs
            world, scalars = features[:, :3 * count].unflatten(1, (count, 3)), features[:, 3 * count:]
            parts = [self.local_vectors(world, frames, update_scale)]
            if self.neighbor_vectors == "mean":
                # A rotation is linear: the mean of the neighbours' vectors, rotated into my frame, equals
                # the mean of the neighbours' vectors in my frame.
                mean = csr_mean(world.flatten(1).contiguous(), graph.edges[0], graph.row_ptr,
                                graph.max_degree).unflatten(1, (count, 3))
                parts.append(self.local_vectors(mean, frames, update_scale))
            elif self.neighbor_vectors == "edge":
                source, target = graph.edges[0], graph.edges[1]
                messages = torch.cat((self.local_vectors(world[source], frames[target], update_scale[target]),
                                      scalars[source]), -1)
            features = torch.cat((*parts, scalars), -1)
        if self.independent_axes:
            features = features.reshape(features.shape[0], -1, 3).transpose(1, 2)
        dtype = self.input_encoder[0].weight.dtype
        hidden = self.input_encoder(features.to(dtype))
        if messages is not None:
            messages = self.input_encoder(messages.to(dtype))
        if self.message_passing == "edge":
            if positions is None or graph.inverse_rest is None:
                raise ValueError("message_passing: edge needs positions and a graph built with rest positions")
            edge = self.edge_encoder(edge_features(positions, graph).to(dtype))
        for index in range(self.depth):
            block = self.blocks[0 if self.share_message_passing else index]
            if self.message_passing == "edge":
                hidden, edge = block(hidden, edge, graph)
            elif messages is not None and index == 0:
                hidden = block(hidden, graph, messages)
            else:
                hidden = block(hidden, graph)
        normalized = self.output_norm(hidden)
        scale_features = normalized if self.scale_layer_norm else hidden
        direction = self.direction_head(normalized)
        if self.independent_axes:
            direction = direction.squeeze(-1)
        if descent is not None:
            # Steepest descent with the learned step scale. The head stays in the graph with weight zero,
            # so its parameters keep a (zero) gradient and the optimizer needs no special case.
            return scale_features, descent.to(direction.dtype) + 0.0 * direction
        if self.equivariance == "frame":
            local = (direction if self.scale_mode == "none" else torch.tanh(direction)).to(frame.dtype)
            return scale_features, (frame @ local[:, :, None]).squeeze(-1)
        if self.equivariance == "basis":
            coefficients = direction.to(basis.dtype)
            vector = (coefficients[:, :6, None] * basis).sum(1)
            if up is not None:
                vector = vector + coefficients[:, 6:] * up
            return scale_features, vector if self.scale_mode == "none" else bounded(vector)
        return scale_features, direction if self.scale_mode == "none" else torch.tanh(direction)

    def forward_packed(self, features, graph, previous_log_scale, lengths, node_ids, positions=None, frames=None):
        """Evaluate disjoint meshes together, retaining per-trajectory normalization."""
        frame = (packed_moment_frame(positions, lengths, node_ids)[node_ids]
                 if self.equivariance == "frame" else None)
        local = None
        if self.equivariance == "local":
            scale = previous_log_scale.exp().clamp_min(torch.finfo(previous_log_scale.dtype).tiny)
            local = (frames, scale if self.scale_mode == "per_node" else scale.squeeze(1)[node_ids])
        hidden, direction = self.encode(features, graph, positions, frame, local)
        if self.direction_normalization == "rms":
            mean_square = torch.segment_reduce(direction.square().sum(-1), "sum", lengths=lengths, unsafe=True) / (3 * lengths)
            direction = direction / mean_square.clamp_min(DIRECTION_FLOOR ** 2).sqrt()[node_ids, None]
        elif self.direction_normalization == "node":
            direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(DIRECTION_FLOOR)
        direction = NormalizePackedBackward.apply(direction, lengths, node_ids)
        if self.scale_mode == "none":
            return (self.to_world(direction.to(previous_log_scale.dtype), frames),
                    torch.full_like(previous_log_scale, math.log(self.initial_scale)))
        if self.scale_mode == "per_node":
            controller = NormalizePackedBackward.apply(
                self.scale_controller(self.scale_context(hidden, graph)), lengths, node_ids)
            log_scale = self.accumulate_scale(controller, previous_log_scale)
            return self.to_world(log_scale.exp() * direction, frames), log_scale
        pooled = torch.segment_reduce(hidden, "mean", lengths=lengths, unsafe=True)
        controller = NormalizeBackward.apply(self.scale_controller(pooled[:, None]))
        log_scale = self.accumulate_scale(controller, previous_log_scale)
        return self.to_world(log_scale.exp().squeeze(1)[node_ids] * direction, frames), log_scale

    def scale_context(self, features, graph):
        """Average the scale features over each vertex and its neighbours, `scale_context_rings` times."""
        for _ in range(self.scale_context_rings):
            features = csr_mean(features.flatten(1).contiguous(), graph.edges[0], graph.row_ptr,
                                graph.max_degree).reshape_as(features)
        return features

    def initial_history(self, positions, edge_length=None):
        """edge_length: the mean rest edge length of the mesh; needed when initial_scale_unit is edge."""
        scale = self.initial_scale
        if self.initial_scale_unit == "edge":
            if edge_length is None:
                raise ValueError("initial_scale_unit edge needs the mean rest edge length of the mesh")
            scale = scale * edge_length
        history = History.zeros(positions, scale, self.history_window)
        if self.scale_mode == "per_node":
            history.log_scale = history.log_scale.expand_as(positions).clone()
        return history

    def scale_controller(self, features):
        controller = self.scale_head(features)
        if self.independent_axes:
            controller = controller.squeeze(-1)
        if self.scale_mode == "per_iteration":
            return controller
        return 2.0 * torch.tanh(controller / 2.0) - 1.0

    def accumulate_scale(self, controller, previous_log_scale):
        controller = controller.to(previous_log_scale.dtype)
        if self.scale_mode == "per_iteration":
            return math.log(self.initial_scale) + controller
        return previous_log_scale + controller
