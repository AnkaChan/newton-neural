# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exchange G2 features between articulations that participate in the same MuJoCo rows."""

import torch
import warp as wp
from torch import nn


@wp.kernel(enable_backward=False)
def _row_support(
    sparse: bool,
    nv: int,
    owner: wp.array[wp.int32],
    counts: wp.array[wp.int32],
    rowadr: wp.array2d[wp.int32],
    rownnz: wp.array2d[wp.int32],
    col: wp.array3d[wp.int32],
    jac: wp.array3d[wp.float32],
    out: wp.array3d[wp.float32],
):
    world, row = wp.tid()
    if row >= counts[world]:
        return
    size = nv
    offset = int(0)
    if sparse:
        size = rownnz[world, row]
        offset = rowadr[world, row]
    for k in range(size):
        dof = k
        x = float(0.0)
        if sparse:
            dof = col[world, 0, offset + k]
            x = jac[world, 0, offset + k]
        else:
            x = jac[world, row, k]
        tree = owner[dof]
        out[world, row, tree] += x * x


def adjacency(data, sparse, owner, trees):
    """Use all assembled rows, including candidate contacts, for the duration of one solve."""
    e = data.efc
    jac = wp.to_torch(e.J)
    support = jac.new_zeros(data.nworld, data.njmax, trees)
    wp.launch(
        _row_support,
        dim=support.shape[:2],
        inputs=[sparse, owner.numel(), wp.from_torch(owner), data.nefc, e.J_rowadr, e.J_rownnz, e.J_colind, e.J],
        outputs=[wp.from_torch(support)],
        device=data.qpos.device,
    )
    # D times the product of the two Jacobian block norms bounds the cross term per row.
    diagonal = wp.to_torch(e.D)[:, : data.njmax]
    blocks = support.sqrt()
    weights = torch.where(support > 0, diagonal.unsqueeze(2), 0.0)
    return off_diagonal(blocks.transpose(1, 2).bmm(blocks * weights))


def off_diagonal(graph):
    return graph.masked_fill(torch.eye(graph.size(-1), device=graph.device, dtype=torch.bool), 0.0)


def mean(matrix):
    count = matrix.sum(-1, keepdim=True)
    return matrix / torch.where(count > 0, count, 1.0)


def components(graph):
    """Return a mean broadcast that cannot cross a disconnected component or batch boundary."""
    n = graph.shape[-1]
    reach = (graph > 0) | torch.eye(n, dtype=torch.bool, device=graph.device)
    for _ in range((n - 1).bit_length()):
        paths = reach.float()
        reach = paths.bmm(paths) > 0
    return mean(reach.float())


def match(graph):
    """Match mutually strongest neighbors in parallel. Keep unmatched nodes as singleton clusters."""
    n = graph.shape[-1]
    ids = torch.arange(n, device=graph.device).expand(graph.shape[:2])
    peer = graph.argmax(-1)
    mutual = (peer.gather(1, peer) == ids) & (graph.amax(-1) > 0)
    parent = torch.where(mutual, torch.minimum(ids, peer), ids)
    # Retain fixed padded capacity across worlds. Empty columns never send messages.
    return (parent.unsqueeze(-1) == ids.unsqueeze(1)).float()


def hierarchy(graph, mode):
    """Keep the original graph and the restriction and prolongation operators on the device."""
    active = graph.amax(-1, keepdim=True) > 0
    global_mean = None if mode == "local" else components(graph)
    levels = []
    if mode == "unet":
        for _ in range(2):
            expand = match(graph)
            reduce = expand.transpose(1, 2)
            coarse = off_diagonal(reduce.bmm(graph).bmm(expand))
            levels.append((mean(reduce), expand, mean(coarse)))
            graph = coarse
    return active, global_mean, levels


class Message(nn.Module):
    """Update each node from its own latent and a weighted mean of neighbors."""

    def __init__(self, width):
        super().__init__()
        self.update = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, x, adj):
        return self.norm(x + self.update(torch.cat((x, adj.bmm(x)), dim=-1)))


class ArticulationGraph(nn.Module):
    """Refine the joint direction and scale branches through a shared 64-channel tree representation."""

    def __init__(self, mode, width):
        super().__init__()
        if mode not in ("local", "component", "unet"):
            raise ValueError("Unknown articulation graph")
        self.mode = mode
        self.encode = nn.Linear(2 * width, 64)
        self.local = Message(64)
        self.decode = nn.Linear(64, 2 * width, bias=False)
        if mode != "local":
            self.component = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))
        if mode == "unet":
            self.down = nn.ModuleList([Message(64) for _ in range(2)])
            self.up = nn.ModuleList([nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 64)) for _ in range(2)])

    def forward(self, pooled, graph):
        weights, active, global_mean, levels = graph
        x = self.local(self.encode(pooled), weights)
        skips = []
        for i, (reduce, _, coarse) in enumerate(levels):
            skips.append(x)
            x = self.down[i](reduce.bmm(x), coarse)
        if global_mean is not None:
            # Weight the bottleneck by the original articulation count in each cluster.
            expand_all = global_mean
            for _, expand, _ in levels:
                expand_all = expand_all.bmm(expand)
            context = self.component(expand_all.bmm(x))
            for reduce, _, _ in levels:
                context = reduce.bmm(context)
            x = x + context
        for i in reversed(range(len(levels))):
            expanded = levels[i][1].bmm(x)
            x = skips[i] + self.up[i](torch.cat((skips[i], expanded), dim=-1))
        return (self.decode(x) * active).chunk(2, dim=-1)
