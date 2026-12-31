"""Check training budget coverage independently of the frozen v2 evaluation recipe."""

from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from leco._src.config import load_config
from leco._src.nn.network import LearnedOptimizer
from leco._src.training.batch import TrainingBatch
from leco._src.training.pool import EpisodePool

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_v3_budgets():
    assert load_config(CONFIGS / "deformable_v2.yaml").train.iteration_budgets == [10, 20, 30]
    assert load_config(CONFIGS / "deformable_v3.yaml").train.iteration_budgets == [5, 10, 20, 30]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_five_iterations():
    cfg = load_config(CONFIGS / "deformable_v3.yaml")
    if not (Path(cfg.data.soma_root) / "manifest.json").exists():
        pytest.skip("SOMA assets required")
    net = LearnedOptimizer(**asdict(cfg.network)).cuda()
    pool = EpisodePool(cfg, net, "cuda", torch.Generator().manual_seed(cfg.seed))
    index = next(i for i, e in enumerate(pool.episodes) if e.solver.config.iterations == 5)
    episode = pool.episodes[index]
    batch = TrainingBatch(net)
    for k in range(5):
        assert episode.state.iteration == k
        completed = batch.iterate(pool.episodes, [index], body_stiffness=1000.0, cloth_stiffness=1000.0)
        completed = pool.screen_completed(completed, selected_count=1)
        assert len(completed) == 1
        pool.accept_many(completed, 1)
    assert episode.state.frame == 1
