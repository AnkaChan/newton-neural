"""Dense folds must not silently lose contacts when a grid row fills."""

import pytest
import torch
from leco._src.config import SolverConfig
from leco._src.geometry.collision import Detector
from leco._src.nn.network import LearnedOptimizer
from leco._src.sim.builder import ModelBuilder
from leco._src.sim.model import PhysicsConfig
from leco._src.solver.solver_learned import SolverLearned


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dense_layers():
    tri = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]], device="cuda")
    x = torch.cat([tri + i * tri.new_tensor([0.0, 0.0, 0.001]) for i in range(5)])
    faces = torch.arange(len(x), device="cuda").view(-1, 3)
    model = ModelBuilder(x, faces).build(config=PhysicsConfig(vertex_contact_buffer_size=1, edge_contact_buffer_size=1))
    detector = Detector(model, broad_phase="hash_grid")
    pairs = detector.detect(x, 0.01)
    assert detector.grid_query is not None
    expected = {(i, j) for i in range(15) for j in range(5) if i // 3 != j}
    assert set(zip(pairs.vertex_ids.tolist(), pairs.face_ids.tolist(), strict=True)) == expected
    assert len(pairs.vertex_ids) == len(expected)
    ee = list(zip(pairs.first_edge_ids.tolist(), pairs.second_edge_ids.tolist(), strict=True))
    assert len(ee) == len(set(ee))
    assert len(ee) > len(model.edges)
    assert all((j, i) in ee for i, j in ee)
    solver = SolverLearned(
        model,
        LearnedOptimizer().cuda().eval(),
        faces[:0],
        config=SolverConfig(collision_broad_phase="bvh", collision_query_radius=0.01),
    )
    other = solver.detect(x).contacts
    assert solver.detector.grid_query is None
    assert set(zip(other.vertex_ids.tolist(), other.face_ids.tolist(), strict=True)) == expected
    assert set(zip(other.first_edge_ids.tolist(), other.second_edge_ids.tolist(), strict=True)) == set(ee)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_grid_keys_across_mesh_sizes():
    from leco._src.geometry.collision_grid import grid_keys  # noqa: PLC0415

    for size in range(10, 21):
        points = torch.zeros((size + 2, 3), device="cuda")
        faces = torch.arange(size + 2, device="cuda").unfold(0, 3, 1).contiguous()
        keys, cell = grid_keys(points, faces, 0.01)
        assert keys.shape == (size,)
        assert keys.count_nonzero() == 0
        assert cell > 0.01
