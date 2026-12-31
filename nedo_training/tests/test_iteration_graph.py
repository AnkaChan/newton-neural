"""Check the real CUDA iteration path across frame boundaries and resets."""

from dataclasses import replace

import pytest
import torch
import warp as wp
from leco._src.config import SolverConfig
from leco._src.nn.network import LearnedOptimizer
from leco._src.sim.builder import ModelBuilder
from leco._src.sim.control import Control
from leco._src.sim.state import State
from leco._src.solver.solver_learned import SolverLearned

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def make_pair(window, **options):
    wp.init()
    torch.manual_seed(17)
    x = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.1], [0.1, 0.0, 0.1]], device="cuda")
    faces = torch.tensor([[0, 2, 1], [1, 2, 3]], device="cuda")
    model = ModelBuilder(x, faces, pinned=torch.arange(4, device="cuda") == 0).build()
    net = (
        LearnedOptimizer(
            history_window=window,
            scale_mode="per_node",
            equivariance="local",
            isotropic_scale=True,
            use_pin_feature=False,
        )
        .cuda()
        .eval()
    )
    torch.nn.init.normal_(net.direction_head[-1].weight, std=0.02)
    config = SolverConfig(iterations=2, **options)
    return tuple(SolverLearned(model, net, faces, config=replace(config, cuda_graph=graph)) for graph in (False, True))


def compare(solvers, window):
    x = solvers[0].model.rest
    states = [State(x.clone(), torch.zeros_like(x)) for _ in solvers]
    for frame in range(3):
        body = x + x.new_tensor([0.0, -0.01 + frame * 0.0001, 0.0])
        shift = x.new_tensor([0.0, 0.0001, 0.0])
        control = Control(body, body + shift, x[:1] + (frame + 1) * shift, torch.full_like(x, 1e-5 * (frame + 1)))
        for solver, state in zip(solvers, states, strict=True):
            solver.step(state, control, compute_energy=False)
            assert state.frame == frame + 1
        assert solvers[1].iteration_graph is not None
        a, b = states
        for field in ("positions", "velocity"):
            torch.testing.assert_close(getattr(a, field), getattr(b, field))
        for field in ("last_gradient", "last_update", "log_scale", "older"):
            torch.testing.assert_close(getattr(a.history, field), getattr(b.history, field))
        assert torch.count_nonzero(b.history.last_update[:, 0]) == 0
        if window > 1:
            assert torch.count_nonzero(b.history.older[:, 0, 3:6]) == 0
            assert torch.count_nonzero(b.history.older[:, 1:, 3:6]) > 0
            if window > 2 and frame == 0:
                assert torch.count_nonzero(b.history.older[..., 6:]) == 0


@pytest.mark.parametrize("window", [1, 3, 5])
def test_history(window):
    solvers = make_pair(window, dat=False)
    compare(solvers, window)
    graph = solvers[1].iteration_graph
    compare(solvers, window)
    assert graph is solvers[1].iteration_graph
