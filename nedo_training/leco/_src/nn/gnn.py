import torch
from torch import nn

from .features import MeshGraph
from .kernels import csr_mean


class MeanGraphBlock(nn.Module):
    """Mean neighbor aggregation followed by residual node updates."""

    def __init__(self, width: int, neighbor_projection: bool = True,
                 node_update_input: str = "combined",
                 aggregation_layer_norm: bool = True, mlp_layer_norm: bool = True, aggregate: bool = True):
        super().__init__()
        # aggregate=False is the context-window-0 ablation: the block and its parameters stay, but each vertex
        # reads itself in place of the mean of its neighbours.
        self.aggregate = aggregate
        if node_update_input not in {"combined", "neighbors"}:
            raise ValueError("node_update_input must be combined or neighbors")
        if node_update_input == "neighbors" and neighbor_projection:
            raise ValueError("neighbors update requires neighbor_projection: false")
        self.node_update_input = node_update_input
        self.norm1 = nn.LayerNorm(width) if aggregation_layer_norm else nn.Identity()
        self.projection = nn.Linear(width, width) if neighbor_projection else nn.Identity()
        self.norm2 = nn.LayerNorm(width) if mlp_layer_norm else nn.Identity()
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: torch.Tensor, graph: MeshGraph, messages: torch.Tensor | None = None) -> torch.Tensor:
        values = self.norm1(x)
        if messages is not None and self.aggregate:
            # One row per edge in place of the source vertex's features (equivariance: local, neighbor_vectors:
            # edge). The edges are sorted by destination, so the mean of a vertex is over a contiguous segment.
            lengths = graph.row_ptr[1:] - graph.row_ptr[:-1]
            mean = torch.segment_reduce(self.norm1(messages).float(), "mean", lengths=lengths, unsafe=True).to(values.dtype)
        else:
            mean = (csr_mean(values.flatten(1).contiguous(), graph.edges[0], graph.row_ptr,
                             graph.max_degree).reshape_as(values) if self.aggregate else values)
        if self.node_update_input == "neighbors":
            return x + self.mlp(self.norm2(mean))
        x = x + self.projection(mean)
        return x + self.mlp(self.norm2(x))


class AttentionGraphBlock(nn.Module):
    """The same residual block with multi-head attention over the 1-ring in place of the neighbour mean.

    Graph-transformer ablation. Every vertex attends to its neighbours and to itself (the graph has self loops).
    Attention is local: global attention over all vertices does not fit meshes with tens of thousands of vertices.
    """

    def __init__(self, width: int, heads: int = 4, aggregation_layer_norm: bool = True, mlp_layer_norm: bool = True):
        super().__init__()
        if type(heads) is not int or heads < 1 or width % heads:
            raise ValueError("attention_heads must be a positive divisor of width")
        self.heads = heads
        self.norm1 = nn.LayerNorm(width) if aggregation_layer_norm else nn.Identity()
        self.query, self.key, self.value = nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width) if mlp_layer_norm else nn.Identity()
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: torch.Tensor, graph: MeshGraph) -> torch.Tensor:
        values = self.norm1(x)
        count, width = values.shape[0], values.shape[-1]
        heads, size = self.heads, width // self.heads
        source, target = graph.edges[0], graph.edges[1]
        query = self.query(values).reshape(count, heads, size)
        key = self.key(values).reshape(count, heads, size)
        value = self.value(values).reshape(count, heads, size)
        scores = (query[target] * key[source]).sum(-1) / size ** 0.5                     # [edges, heads]
        index = target[:, None].expand(-1, heads)
        peak = scores.new_full((count, heads), float("-inf")).scatter_reduce(0, index, scores.detach(), "amax", include_self=True)
        weights = (scores - peak[target]).exp()
        total = weights.new_zeros((count, heads)).index_add_(0, target, weights)
        weights = weights / total[target]
        message = value.new_zeros((count, heads, size)).index_add_(0, target, weights[:, :, None] * value[source])
        x = x + self.projection(message.reshape(x.shape))
        return x + self.mlp(self.norm2(x))


class EdgeGraphBlock(nn.Module):
    """Standard GNN block (MeshGraphNets style): edge latents are updated from both end vertices and summed into the vertices.

    The edge latents come from an edge encoder over geometric edge features. The node side keeps the residual
    pre-norm layout of the other blocks.
    """

    def __init__(self, width: int, aggregation_layer_norm: bool = True, mlp_layer_norm: bool = True):
        super().__init__()
        norm = lambda on: nn.LayerNorm(width) if on else nn.Identity()
        self.norm1, self.edge_norm, self.message_norm = norm(aggregation_layer_norm), norm(aggregation_layer_norm), norm(aggregation_layer_norm)
        self.edge_mlp = nn.Sequential(nn.Linear(3 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.norm2 = norm(mlp_layer_norm)
        self.mlp = nn.Sequential(nn.Linear(2 * width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: torch.Tensor, edge: torch.Tensor, graph: MeshGraph) -> tuple[torch.Tensor, torch.Tensor]:
        values = self.norm1(x)
        source, target = graph.edges[0], graph.edges[1]
        edge = edge + self.edge_mlp(torch.cat((self.edge_norm(edge), values[source], values[target]), -1))
        message = edge.new_zeros(x.shape).index_add_(0, target, edge)
        return x + self.mlp(torch.cat((self.norm2(x), self.message_norm(message)), -1)), edge
