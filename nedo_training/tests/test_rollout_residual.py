"""Measure the final/initial gradient norm, excluding pin reactions."""

import torch
from data_review.rollout_v2 import gradient_norms, residual_ratios


def test_free_residual():
    pinned = torch.tensor([False, True])
    before = gradient_norms(torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 12.0]]), pinned)
    after = gradient_norms(torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]), pinned)
    ratios = residual_ratios(before, after)
    assert ratios["r_rel"] == 0.2
    assert ratios["r_rel_all"] == 1 / 13
    assert residual_ratios(torch.zeros_like(before), after)["r_rel"] is None
