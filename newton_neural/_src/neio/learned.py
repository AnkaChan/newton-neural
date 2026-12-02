# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""What NeIO rigid and NeIO deformable share.

Both optimizers load a :class:`~newton_neural._src.neio.network.NeIONetwork` from a checkpoint, run it under the
precision and the compile option of their solver, and keep a history per node: the gradients and the updates of the
last ``history_window`` iterations and the logarithm of the step scale of each normalisation group. This module
holds that shared part, the option for the history at the start of a step, and the history reset of a group with a
value that is not finite.
"""

from __future__ import annotations

import copy
import os
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import torch
import warp as wp
from torch import Tensor, nn

from ..core import checkpoint as checkpoint_file
from ..core.compilation import with_own_code
from ..core.precision import AUTOCAST_DTYPES, SWITCH_LOCK, TOLERANCES, Float32Products, Precision
from ..core.warp_inference import InferenceBackend
from .network import Graph, NeIONetwork, group_rms, record_warp_inference
from .optimizer import NeuralIntrinsicOptimizer

if TYPE_CHECKING:
    from ..solvers.solver_neio import SolverNeIO

HISTORY_AT_STEP_START = ("clear", "carry", "keep_scale")
"""Values of ``history_at_step_start``."""

WEIGHTS = Path(__file__).parent / "weights"
"""Folder of the checkpoints that come with the package."""


class LearnedOptimizer(NeuralIntrinsicOptimizer):
    """Base of :class:`NeIORigid` and :class:`NeIODeformable`.

    Args:
        checkpoint: File in the newton-neural checkpoint format. ``None`` loads the file of the package.
        scale_by: The normalisation group: the nodes that share one step scale and the pooled mean of the scale
            head. NeIO deformable takes the gradient RMS over the same group; NeIO rigid takes it over each object.
            ``None`` selects the first value of the subclass.
        history_at_step_start: What the first iteration of a step sees of the last step. ``"clear"``: no history,
            and the step scale starts at its initial value. ``"carry"``: the history and the step scale of the last
            step. ``"keep_scale"``: no history, but the step scale of the last step. ``None`` selects the value
            that the network of the subclass trained with. This option is temporary: it is removed when the
            comparison of the three values is done.
    """

    scale_by_values: ClassVar[tuple[str, ...]] = ()
    """The normalisation groups of the subclass; the first is its default."""

    history_at_step_start_default: ClassVar[str] = "clear"
    """The value of ``history_at_step_start`` that the network of the subclass trained with."""

    packaged_checkpoint: ClassVar[str] = ""
    """Name of the checkpoint of the package for the subclass."""

    def __init__(
        self,
        *,
        checkpoint: str | os.PathLike[str] | None = None,
        scale_by: str | None = None,
        history_at_step_start: str | None = None,
    ) -> None:
        super().__init__()
        scale_by = self.scale_by_values[0] if scale_by is None else scale_by
        if history_at_step_start is None:
            history_at_step_start = self.history_at_step_start_default
        if scale_by not in self.scale_by_values:
            raise ValueError(f"scale_by must be one of {self.scale_by_values}, got {scale_by!r}")
        if history_at_step_start not in HISTORY_AT_STEP_START:
            raise ValueError(
                f"history_at_step_start must be one of {HISTORY_AT_STEP_START}, got {history_at_step_start!r}"
            )
        self.scale_by = scale_by
        self.history_at_step_start = history_at_step_start
        self.checkpoint = Path(WEIGHTS / self.packaged_checkpoint if checkpoint is None else checkpoint)
        manifest, state = checkpoint_file.read(self.checkpoint)
        holder = NeuralIntrinsicOptimizer.registered(str(manifest.get("model")))
        if holder is not type(self):
            raise ValueError(
                f"{self.checkpoint} holds the weights of {holder.__name__}, and {type(self).__name__} was asked "
                "to load it"
            )
        settings = dict(manifest.get("settings", {}))
        self._check_settings(settings)
        self.metadata: dict[str, Any] = dict(manifest.get("metadata", {}))
        self.network = NeIONetwork(**settings)
        self.network.load_state_dict(state, strict=True)
        self.network.eval()
        for parameter in self.network.parameters():
            parameter.requires_grad_(False)
        self.graph: Graph | None = None
        self.precision = Precision.FP32
        self.compiled = False
        self.backend = InferenceBackend.TORCH
        self._deployed_call = None  # the network call under the precision and compile option; set by _deploy
        self._checked = False

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(checkpoint={self.checkpoint.name!r}, "
            f"training_step={self.metadata.get('training_step')}, scale_by={self.scale_by!r}, "
            f"history_at_step_start={self.history_at_step_start!r})"
        )

    def _check_settings(self, settings: dict[str, Any]) -> None:
        """Raise ``ValueError`` when ``settings`` of a checkpoint hold a value that this optimizer does not
        support. Every value is checked against a closed list; there is no silent fallback."""
        raise NotImplementedError

    # --------------------------------------------------------------------------------------------- deployment
    def _deploy(self, solver: SolverNeIO) -> None:
        """Move the network to the device of ``solver`` and build its call under the precision and the compile
        option of the solver. The first call after this is checked against eager IEEE float32."""
        device = torch.device(wp.device_to_torch(solver.model.device))
        self.network.to(device)
        self.precision = solver.precision
        self.compiled = solver.compiled
        self.backend = solver.backend
        self._checked = False
        if self.backend is InferenceBackend.WARP:
            self._deployed_call = None  # recorded by _set_graph: the launches depend on the graph of the model
            return
        dtype = AUTOCAST_DTYPES.get(self.precision)
        deployed = self.network if dtype is None else _with_linear_dtype(self.network, dtype)
        device_type = device.type

        def forward(
            features: Tensor,
            source: Tensor,
            target: Tensor,
            inv_degree: Tensor,
            group: Tensor,
            inv_group_size: Tensor,
            log_scale: Tensor,
        ) -> tuple[Tensor, Tensor]:
            with torch.autocast(device_type, dtype=dtype, enabled=dtype is not None):
                return deployed(features, source, target, inv_degree, group, inv_group_size, log_scale)

        if self.compiled:
            forward = torch.compile(with_own_code(forward), fullgraph=True, dynamic=False)
        self._deployed_call = forward
        self._checked = False

    def _network(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """(direction [N, V], new log step scale [G, S]) of the deployed network for the node inputs."""
        graph = self.graph
        inputs = (
            features,
            graph.source,
            graph.target,
            graph.inv_degree,
            graph.group,
            graph.inv_group_size,
            self.log_scale,
        )
        if features.device.type != "cuda":
            outputs = self._deployed_call(*inputs)
        else:
            with SWITCH_LOCK, Float32Products(tensor_float=self.precision is not Precision.FP32):
                outputs = self._deployed_call(*inputs)
        if not self._checked:
            self._check(inputs, outputs)
            self._checked = True
        return outputs

    def _check(self, inputs: tuple[Tensor, ...], outputs: tuple[Tensor, Tensor]) -> None:
        """Validate the first deployed call against the eager network in IEEE float32. It reads back to the
        host, which the first step of a solver may do."""
        device_type = inputs[0].device.type
        ieee = Float32Products(tensor_float=False) if device_type == "cuda" else nullcontext()
        with SWITCH_LOCK, ieee, torch.autocast(device_type, enabled=False):
            direction, log_scale = self.network(*inputs)
        old_log_scale = inputs[-1]
        error = 0.0
        # the direction is in (-1, 1); the change of the log step scale is in (-3, 1)
        for value, expected in ((outputs[0], direction), (outputs[1] - old_log_scale, log_scale - old_log_scale)):
            if value.numel():
                error = max(error, ((value - expected).abs().max() / expected.abs().max().clamp_min(1.0)).item())
        tolerance = TOLERANCES[self.precision]
        if not error <= tolerance:  # fails on NaN as well
            raise RuntimeError(
                f"the deployed network of {type(self).__name__} differs from its eager call in IEEE float32 by "
                f"{error:.3g} of its output, more than {tolerance:.3g}. The inputs are not finite, or the compiler "
                f"or the {self.precision.value} precision is at fault"
            )

    # ------------------------------------------------------------------------------------------------ caches
    def _set_graph(
        self,
        pairs: Tensor,
        node_count: int,
        group: Tensor,
        free: Tensor,
        node_world: Tensor,
    ) -> None:
        """Build the node graph, the groups and fresh history buffers; called by ``bind`` of the subclass.

        Args:
            pairs: Undirected neighbour pairs, shape [M, 2].
            node_count: Number of nodes N.
            group: Normalisation group of each node, shape [N].
            free: True for a node that the solver moves, shape [N].
            node_world: World of each node, shape [N]; -1 is Newton's global world.
        """
        # Allocated outside inference mode, so that a later step may write the buffers in place in any mode.
        with torch.inference_mode(False):
            self.graph = Graph(pairs, node_count, group, free)
            self.kinematic = ~self.graph.free
            self.node_world = node_world.to(torch.long).clone()
            device = self.graph.group.device
            vector = self.network.vector_size
            self.last_gradient = torch.zeros(node_count, vector, dtype=torch.float32, device=device)
            self.last_update = torch.zeros(node_count, vector, dtype=torch.float32, device=device)
            # start log step scale of each group [G, S]: the history takes it at the start and at every reset
            start = torch.tensor(self.network.initial_log_scale, dtype=torch.float32, device=device)
            self.initial_log_scale = start.expand(self.graph.group_count, -1).clone()
            self.log_scale = self.initial_log_scale.clone()
            # the (gradient, update) pairs before the last pair, newest first; only a network with a window > 1
            window = self.network.history_window
            self.older = (
                torch.zeros(node_count, 2 * vector * (window - 1), dtype=torch.float32, device=device)
                if window > 1
                else None
            )
            self._gradient = torch.zeros_like(self.last_gradient)
            self._new_log_scale = self.log_scale.clone()
            if self.backend is InferenceBackend.WARP:
                self._deployed_call = self._record_warp_call()

    def _record_warp_call(self) -> Any:
        """The network call of the Warp backend, with the arguments of the PyTorch call. It reads the graph, the
        step scales and the weights that it was recorded with, and returns the same two tensors in every call."""
        inference, features, direction = record_warp_inference(
            self.network, self.graph, self.log_scale, self._new_log_scale
        )
        new_log_scale = self._new_log_scale

        def forward(node_features: Tensor, *_recorded: Tensor) -> tuple[Tensor, Tensor]:
            features.copy_(node_features)
            inference.run()
            return direction, new_log_scale

        return forward

    # ----------------------------------------------------------------------------------------------- history
    def _apply_history_option(self) -> None:
        """Apply ``history_at_step_start``; called at the first iteration of a step."""
        if self.history_at_step_start == "carry":
            return
        self.last_gradient.zero_()
        self.last_update.zero_()
        if self.older is not None:
            self.older.zero_()
        if self.history_at_step_start == "clear":
            self.log_scale.copy_(self.initial_log_scale)

    def _gradient_rms(self, gradient: Tensor) -> Tensor:
        """RMS of the gradient over the free coordinates of each node's group, per node [N, 1]."""
        graph = self.graph
        return group_rms(gradient, graph.free_count, graph.group)[graph.group, None]

    def _store_history(self, gradient: Tensor, update: Tensor, proposed: Tensor) -> None:
        """Store the history after an iteration; a group with a value that is not finite gets the start history.

        ``proposed`` is the update the optimizer returned: the solver zeroes its rows that are not finite, so the
        applied ``update`` no longer shows them. One segment reduction and masked writes; no host read.
        """
        graph = self.graph
        new_scale = self._new_log_scale
        bad_node = ~(
            torch.isfinite(gradient).all(-1) & torch.isfinite(update).all(-1) & torch.isfinite(proposed).all(-1)
        )
        bad_group = torch.zeros(graph.group_count, dtype=torch.float32, device=bad_node.device)
        bad_group = bad_group.index_add_(0, graph.group, bad_node.to(torch.float32)) > 0
        bad_group = bad_group | ~torch.isfinite(new_scale).all(-1)
        bad_rows = bad_group[graph.group][:, None]
        if self.older is not None:
            # the last pair moves in, the oldest pair drops out
            shifted = torch.cat((self.last_gradient, self.last_update, self.older), -1)[:, : self.older.shape[1]]
            self.older.copy_(torch.where(bad_rows, torch.zeros_like(shifted), shifted))
        self.last_gradient.copy_(torch.where(bad_rows, torch.zeros_like(gradient), gradient))
        self.last_update.copy_(torch.where(bad_rows, torch.zeros_like(update), update))
        self.log_scale.copy_(torch.where(bad_group[:, None], self.initial_log_scale, new_scale))

    def reset(self, world_mask: wp.array[wp.bool] | None) -> None:
        """Give the groups of the masked worlds their start history."""
        if self.graph is None or self.graph.node_count == 0:
            return
        graph = self.graph
        if world_mask is None or int(world_mask.shape[0]) == 0:
            nodes = torch.ones(graph.node_count, dtype=torch.bool, device=graph.group.device)
        else:
            mask = wp.to_torch(world_mask).bool() if not torch.is_tensor(world_mask) else world_mask.bool()
            slot = torch.where(
                self.node_world < 0, torch.full_like(self.node_world, mask.shape[0] - 1), self.node_world
            )
            nodes = mask[slot.clamp(max=int(mask.shape[0]) - 1)]
        groups = torch.zeros(graph.group_count, dtype=torch.float32, device=nodes.device)
        groups = groups.index_add_(0, graph.group, nodes.to(torch.float32)) > 0
        rows = groups[graph.group][:, None]
        self.last_gradient.masked_fill_(rows, 0.0)
        self.last_update.masked_fill_(rows, 0.0)
        if self.older is not None:
            self.older.masked_fill_(rows, 0.0)
        self.log_scale.copy_(torch.where(groups[:, None], self.initial_log_scale, self.log_scale))


def _with_linear_dtype(network: NeIONetwork, dtype: torch.dtype) -> NeIONetwork:
    """Copy ``network`` with the parameters of its linear layers stored in ``dtype``, so that a step casts none."""
    deployed = copy.deepcopy(network)
    for module in deployed.modules():
        if isinstance(module, nn.Linear):
            module.to(dtype)
    return deployed
