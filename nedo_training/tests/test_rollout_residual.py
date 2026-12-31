"""Measure the final/initial gradient norm, excluding pin reactions."""

from dataclasses import asdict

import torch
from data_review.common import SHIPPED_WEIGHT, network_state
from data_review.rollout_v2 import gradient_norms, packaged_defaults, residual_ratios
from leco._src.config import load_config
from leco._src.nn.network import LearnedOptimizer


def test_free_residual():
    pinned = torch.tensor([False, True])
    before = gradient_norms(torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 12.0]]), pinned)
    after = gradient_norms(torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]), pinned)
    ratios = residual_ratios(before, after)
    assert ratios["r_rel"] == 0.2
    assert ratios["r_rel_all"] == 1 / 13
    assert residual_ratios(torch.zeros_like(before), after)["r_rel"] is None


def test_packaged_checkpoint():

    recipe, step = packaged_defaults(SHIPPED_WEIGHT)
    settings = load_config(recipe).network
    assert settings.history_window == 3 and settings.use_gradient_magnitude
    assert step == 1_000_000
    LearnedOptimizer(**asdict(settings)).load_state_dict(network_state())
