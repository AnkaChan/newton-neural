from dataclasses import dataclass

import torch

from ..sim.state import History


def soft_clip(value: torch.Tensor) -> torch.Tensor:
    return 10.0 * torch.tanh(value / 10.0)


def asinh_compress(value: torch.Tensor) -> torch.Tensor:
    """Radial compression that keeps the direction: v / |v| * asinh(|v|).

    gradient_normalization "asinh": the network sees the absolute size of each vertex gradient, compressed by
    asinh, instead of the gradient divided by the mesh RMS. The turning point is one solver unit; below it the
    curve is linear, above it logarithmic. The norm is over the three components, so the direction is unchanged.
    """
    norm = value.norm(dim=-1, keepdim=True)
    tiny = torch.finfo(value.dtype).tiny
    return value / norm.clamp_min(tiny) * torch.asinh(norm)


# Per-node gradient normalisation: a vertex whose gradient is below this share of the mesh RMS is
# divided by that floor, not by its own size, so numerical noise at converged vertices stays small.
NODE_RMS_FLOOR = 1.0e-3


def node_rms(value: torch.Tensor, mesh_rms: torch.Tensor) -> torch.Tensor:
    """RMS of each vertex's own vector, not below NODE_RMS_FLOOR times the RMS of its mesh."""
    return torch.maximum(value.norm(dim=-1, keepdim=True) / 3 ** 0.5, NODE_RMS_FLOOR * mesh_rms)


def free_rms(value: torch.Tensor, pinned: torch.Tensor, *, per_axis: bool = False) -> torch.Tensor:
    """RMS over unpinned coordinates, computed separately for each graph."""
    value = value.masked_fill(pinned[None, :, None], 0)
    dims = (1,) if per_axis else (1, 2)
    peak = value.abs().amax(dim=dims, keepdim=True)
    scaled = value / torch.where(peak > 0, peak, torch.ones_like(peak))
    count = ((~pinned).sum() * (1 if per_axis else value.shape[-1])).clamp_min(1)
    mean_square = scaled.square().sum(dim=dims, keepdim=True) / count
    tiny = torch.finfo(value.dtype).tiny
    return (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)


def older_channels(older, mask, gradient_rms, update_scale, use_gradient, use_update, clip=soft_clip, asinh=False):
    """Channels of the (gradient, update) pairs before the last pair (network.history_window > 1).

    Every old gradient is divided by the RMS of the current gradient (or asinh-compressed when asinh is set),
    and every old update by the scale that divides the last update. The network therefore sees how the sizes
    changed over the window.
    """
    channels = []
    for start in range(0, older.shape[-1], 6):
        if use_gradient:
            old_gradient = older[..., start:start + 3].masked_fill(mask, 0)
            channels.append(asinh_compress(old_gradient) if asinh else clip(old_gradient / gradient_rms))
        if use_update:
            channels.append(clip(older[..., start + 3:start + 6].masked_fill(mask, 0) / update_scale))
    return channels


def node_features(
    *, gradient: torch.Tensor, history: History, pinned: torch.Tensor,
    use_current_gradient: bool = True,
    use_history_gradient: bool = True,
    use_history_update: bool = True,
    use_gradient_magnitude: bool = False,
    use_pin_feature: bool = True,
    gradient_normalization: str = "global",
    history_update_normalization: str = "scale",
    clip: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Current gradient with optional history, magnitude, and pin channels.

    Physical gradients are detached to avoid second derivatives. Both gradients
    use the current gradient's global or per-axis RMS. Updates use either the previous XYZ proposal
    scale or their own per-axis RMS over the mesh. The optional log10 gradient
    RMS is shared by all nodes in the graph and precedes the pin flag.
    clip=False leaves out the per-coordinate soft clip of the three vector channels; the equivariant
    networks clip them in their own way. history_update_normalization "none" leaves the last update as it
    is; the local-frame network divides it by the step scales in frame coordinates.
    """
    vector_clip = soft_clip if clip else (lambda value: value)
    asinh = gradient_normalization == "asinh"
    batch, vertices, _ = gradient.shape
    mask = pinned[None, :, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    gradient_rms = free_rms(raw_gradient, pinned, per_axis=gradient_normalization == "per_axis")
    if gradient_normalization == "per_node":
        # Each vertex divides both gradients by the size of its own current gradient.
        gradient_rms = node_rms(raw_gradient, gradient_rms)
    channels = []
    if use_current_gradient:
        channels.append(asinh_compress(raw_gradient) if asinh else vector_clip(raw_gradient / gradient_rms))
    if use_history_gradient:
        last_gradient = history.last_gradient.masked_fill(mask, 0)
        channels.append(asinh_compress(last_gradient) if asinh else vector_clip(last_gradient / gradient_rms))
    if use_history_update:
        last_update = history.last_update.masked_fill(mask, 0)
        tiny = torch.finfo(last_update.dtype).tiny
        if history_update_normalization == "none":
            update_scale = 1.0
        elif history_update_normalization == "scale":
            update_scale = history.log_scale.exp().clamp_min(tiny)
        else:
            value = last_update.detach()
            peak = value.abs().amax(dim=1, keepdim=True)
            scaled = value / torch.where(peak > 0, peak, 1.)
            update_scale = (peak * scaled.square().mean(dim=1, keepdim=True).clamp_min(tiny).sqrt()).clamp_min(tiny)
        channels.append(vector_clip(last_update / update_scale))
    if history.older is not None:
        channels += older_channels(history.older, mask, gradient_rms, update_scale if use_history_update else None,
                                   use_history_gradient, use_history_update, vector_clip, asinh=asinh)
    if use_gradient_magnitude:
        magnitude_rms = (free_rms(raw_gradient, pinned)
                         if gradient_normalization == "per_axis" else gradient_rms)
        channels.append(soft_clip(magnitude_rms.log10()).expand(-1, vertices, -1))
    if use_pin_feature:
        channels.append(pinned.to(gradient.dtype)[None, :, None].expand(batch, vertices, 1))
    return torch.cat(channels, dim=-1), raw_gradient


@dataclass(frozen=True)
class MeshGraph:
    """Edges sorted by destination, with disjoint vertex IDs for batched graphs."""

    edges: torch.Tensor
    row_ptr: torch.Tensor
    max_degree: int
    # Rest geometry of the edges, only for the edge-latent block: 1 / rest length (0 for self loops) and
    # log(rest length / mean rest length of the mesh) (0 for self loops).
    inverse_rest: torch.Tensor | None = None
    log_rest: torch.Tensor | None = None
    # Rest data of the per-vertex frames, only for equivariance: local (see local_frame.py): the rest vector
    # of each edge [edges, 3] (source minus destination) and the rest frame of each vertex [vertices, 3, 3].
    rest_edge: torch.Tensor | None = None
    rest_frame: torch.Tensor | None = None

    @classmethod
    def build(cls, edges: torch.Tensor, vertices: int, batch_size: int = 1, rest: torch.Tensor | None = None) -> "MeshGraph":
        edges = edges[:, edges[1].argsort(stable=True)]
        inverse_rest = log_rest = None
        if rest is not None:
            if batch_size != 1:
                raise ValueError("rest geometry needs batch_size 1")
            length = (rest[edges[0]] - rest[edges[1]]).norm(dim=-1)
            real = length > 0
            mean = length[real].mean() if real.any() else length.new_ones(())
            inverse_rest = torch.where(real, 1.0 / length.clamp_min(1e-12), torch.zeros_like(length))
            log_rest = torch.where(real, (length.clamp_min(1e-12) / mean).log(), torch.zeros_like(length))
        if batch_size > 1:
            offsets = torch.arange(batch_size, device=edges.device) * vertices
            edges = (edges[:, None] + offsets[None, :, None]).reshape(2, -1)
        counts = torch.bincount(edges[1], minlength=batch_size * vertices)
        row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        return cls(edges.contiguous(), row_ptr, int(counts.max()) if counts.numel() else 0, inverse_rest, log_rest)


def packed_node_features(*, gradient, history, pinned, lengths, node_ids,
                         per_node_scale=False,
                         use_current_gradient=True,
                         use_history_gradient=True,
                         use_history_update=True,
                         use_gradient_magnitude=False,
                         use_pin_feature=True,
                         gradient_normalization="global",
                         history_update_normalization="scale",
                         clip=True):
    """The same node channels and per-trajectory RMS for different mesh sizes."""
    vector_clip = soft_clip if clip else (lambda value: value)
    asinh = gradient_normalization == "asinh"
    def reduce(value, operation):
        return torch.segment_reduce(value, operation, lengths=lengths, unsafe=True)

    mask = pinned[:, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    tiny = torch.finfo(raw_gradient.dtype).tiny
    gradient_rms = magnitude_rms = None
    if gradient_normalization in ("global", "per_node") or use_gradient_magnitude:
        peak = reduce(raw_gradient.abs().amax(-1), "max")
        scaled = raw_gradient / torch.where(peak > 0, peak, 1)[node_ids, None]
        count = (reduce((~pinned).to(raw_gradient.dtype), "sum") * 3).clamp_min(1)
        mean_square = reduce(scaled.square().sum(-1), "sum") / count
        gradient_rms = (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)[node_ids, None]
        magnitude_rms = gradient_rms
    if gradient_normalization == "per_node":
        # The magnitude channel reports what the division removed: here the size of each vertex's own gradient.
        gradient_rms = node_rms(raw_gradient, gradient_rms)
        magnitude_rms = gradient_rms
    if gradient_normalization == "per_axis":
        peak = reduce(raw_gradient.abs(), "max")
        scaled = raw_gradient / torch.where(peak > 0, peak, 1.)[node_ids]
        count = reduce((~pinned).to(raw_gradient.dtype), "sum").clamp_min(1)[:, None]
        mean_square = reduce(scaled.square(), "sum") / count
        gradient_rms = (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)[node_ids]
    channels = []
    if use_current_gradient:
        channels.append(asinh_compress(raw_gradient) if asinh else vector_clip(raw_gradient / gradient_rms))
    if use_history_gradient:
        last_gradient = history.last_gradient.masked_fill(mask, 0)
        channels.append(asinh_compress(last_gradient) if asinh else vector_clip(last_gradient / gradient_rms))
    if use_history_update:
        last_update = history.last_update.masked_fill(mask, 0)
        if history_update_normalization == "none":
            update_scale = 1.0
        elif history_update_normalization == "scale":
            scales = history.log_scale.exp().clamp_min(tiny)
            update_scale = scales if per_node_scale else scales.squeeze(1)[node_ids]
        else:
            value = last_update.detach()
            peak = reduce(value.abs(), "max")
            scaled = value / torch.where(peak > 0, peak, 1.)[node_ids]
            mean_square = reduce(scaled.square(), "mean")
            update_scale = (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)[node_ids]
        channels.append(vector_clip(last_update / update_scale))
    if history.older is not None:
        channels += older_channels(history.older, mask, gradient_rms, update_scale if use_history_update else None,
                                   use_history_gradient, use_history_update, vector_clip, asinh=asinh)
    if use_gradient_magnitude:
        channels.append(soft_clip(magnitude_rms.log10()))
    if use_pin_feature:
        channels.append(pinned.to(gradient.dtype)[:, None])
    return torch.cat(channels, dim=-1), raw_gradient


def edge_features(positions: torch.Tensor, graph: MeshGraph) -> torch.Tensor:
    """Five unitless channels per directed edge: current edge vector / rest length, stretch ratio, log relative rest length.

    Self loops give zeros. The positions are not differentiated.
    """
    vector = (positions[graph.edges[0]] - positions[graph.edges[1]]).detach() * graph.inverse_rest[:, None]
    return soft_clip(torch.cat((vector, vector.norm(dim=-1, keepdim=True), graph.log_rest[:, None]), -1))
