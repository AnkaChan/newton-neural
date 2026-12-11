"""Soft sewing and body-surface attachments for separately indexed cloth panels."""
import torch
import warp as wp

from ..geometry.collision_kernels import _from_torch, _warp_stream
from .energy import _EnergyTerms, sum_gradients
from .launch import KernelCache

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.kernel
def _soft_constraints(
    x: wp.array[wp.vec3], indices: wp.array2d[wp.int64], ratios: wp.array[float], stiffness: float,
    ids: wp.array[wp.int64], targets: wp.array[wp.vec3], attachment_stiffness: float,
    values: wp.array[float], gradients: wp.array2d[wp.vec3],
):
    row = wp.tid()
    if row < indices.shape[0]:
        i, j, k = indices[row, 0], indices[row, 1], indices[row, 2]
        r = ratios[row]
        gap = (x[i] - x[j]) - r * (x[k] - x[j])
        if values.shape[0] > 0:
            wp.atomic_add(values, 0, 0.5 * stiffness * wp.dot(gap, gap))
        if gradients.shape[0] > 0:
            force = stiffness * gap
            wp.atomic_add(gradients, 0, i, force)
            wp.atomic_add(gradients, 0, j, -(1.0 - r) * force)
            wp.atomic_add(gradients, 0, k, -r * force)
    if row < ids.shape[0]:
        gap = x[ids[row]] - targets[row]
        if values.shape[0] > 0:
            wp.atomic_add(values, 1, 0.5 * attachment_stiffness * wp.dot(gap, gap))
        if gradients.shape[0] > 0:
            # Backward needs separate derivatives for independently weighted terms.
            term = 1 if gradients.shape[0] == 2 else 0
            wp.atomic_add(gradients, term, ids[row], attachment_stiffness * gap)


class SewingEnergy:
    """Add analytic seam and support derivatives to the physical objective."""

    def __init__(self, base, indices, ratios, stiffness, attachment_ids, attachment_stiffness):
        wp.init()
        self.base = base
        self.indices, self.ratios, self.stiffness = indices, ratios, stiffness
        self.attachment_ids, self.attachment_stiffness = attachment_ids, attachment_stiffness
        self.targets = None
        self.kernels = KernelCache()
        self.empty_values = ratios.new_empty(0)
        self.empty_gradients = ratios.new_empty((0, 0, 3))
        self.empty_targets = ratios.new_empty((0, 3))

    def extra(self, candidate, *, compute_values=True, compute_gradients=True, gradient=None):
        differentiate = compute_values and torch.is_grad_enabled() and candidate.requires_grad
        if len(self.attachment_ids) and self.targets is None:
            raise ValueError('body attachment targets must be set before evaluation')
        values = candidate.new_zeros(2) if compute_values else self.empty_values
        if differentiate:
            derivatives = candidate.new_zeros((2, *candidate.shape))
        elif compute_gradients:
            derivatives = (torch.zeros_like(candidate) if gradient is None else gradient)[None]
        else:
            derivatives = self.empty_gradients
        count = max(len(self.indices), len(self.attachment_ids))
        if count:
            targets = self.empty_targets if self.targets is None else self.targets
            x = self.kernels.array('candidate', candidate, wp.vec3)
            indices = self.kernels.array('indices', self.indices)
            ratios = self.kernels.array('ratios', self.ratios)
            ids = self.kernels.array('ids', self.attachment_ids)
            targets = self.kernels.array('targets', targets, wp.vec3)
            with wp.ScopedStream(_warp_stream(candidate.device), sync_enter=False, sync_exit=False):
                self.kernels.launch(_soft_constraints, count, inputs=[
                    x, indices, ratios, self.stiffness, ids, targets, self.attachment_stiffness,
                    _from_torch(values), _from_torch(derivatives, dtype=wp.vec3)])
        if differentiate:
            values = _EnergyTerms.apply(candidate, values, derivatives, None)
        terms = {'sewing': values[0]} if compute_values else {}
        if compute_values and len(self.attachment_ids):
            terms['attachment'] = values[1]
        derivative = None
        if compute_gradients:
            derivative = sum_gradients(derivatives) if differentiate else derivatives[0]
        return terms, derivative

    @torch.no_grad()
    def value_and_gradient(self, candidate, *args, **kwargs):
        value, gradient, terms = self.base.value_and_gradient(candidate, *args, **kwargs)
        extra, _ = self.extra(candidate, gradient=gradient)
        return value + sum(extra.values()), gradient, terms | extra

    def evaluate(self, candidate, *args, **kwargs):
        value, terms = self.base.evaluate(candidate, *args, **kwargs)
        extra, _ = self.extra(candidate, compute_gradients=False)
        return value + sum(extra.values()), terms | extra

    @torch.no_grad()
    def gradient(self, candidate, *args, **kwargs):
        gradient = self.base.gradient(candidate, *args, **kwargs)
        self.extra(candidate, compute_values=False, gradient=gradient)
        return gradient
