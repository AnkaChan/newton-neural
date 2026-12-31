"""Tetrahedral bodies in the training package: layout, energy, training path, contact, network groups.

The last test compares with the inference solver (Newton and newton_neural); it is skipped where Newton
is not installed.
"""
from dataclasses import asdict, replace
import math
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from smoke_tets import block, scene, scene_pool, sheet  # noqa: E402
from leco._src.config import load_config  # noqa: E402
from leco._src.data.sequence import Sequence  # noqa: E402
from leco._src.geometry.collision import SurfaceDetector  # noqa: E402
from leco._src.nn.network import LearnedOptimizer  # noqa: E402
from leco._src.sim.builder import ModelBuilder  # noqa: E402
from leco._src.sim.model import Material, PhysicsConfig, TetMaterial  # noqa: E402
from leco._src.sim.state import State  # noqa: E402
from leco._src.solver.energy import BatchedEnergy, Energy, TERM_NAMES  # noqa: E402
from leco._src.solver.solver_learned import SolverLearned  # noqa: E402
from leco._src.solver.tet_elasticity import TET_TERM_NAMES  # noqa: E402
from leco._src.training.batch import TrainingBatch  # noqa: E402
from leco._src.training.pool import cpu_fields  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the physical objective runs on CUDA")
DEVICE = "cuda"
MATERIAL = TetMaterial(density=800., young_modulus=2e5, poisson_ratio=.3, damping=2.)
ROWS = len(TERM_NAMES)


def mixed(tet_material=MATERIAL, config=None, **kwargs):
    """A sheet above a block in one vertex array: cloth vertices first, then the tet vertices."""
    cloth, faces = sheet(cells=6)
    solid, tets = block(cells=3, side=.15)
    rest = torch.cat((cloth + cloth.new_tensor([0, .2, 0]), solid)).to(DEVICE)
    builder = ModelBuilder(rest, faces.to(DEVICE), tets=(tets + len(cloth)).to(DEVICE), **kwargs)
    return builder.build(Material(), config or PhysicsConfig(), tet_material), len(cloth)


def reference(model, x, start, row):
    """Independent FP64 energy of one tet row from the deformation gradient."""
    mu, lam, damping = model.tet_materials.double().unbind(1)
    lam = lam + mu
    inverse = model.tet_dm_inverse.double()
    volume = 1 / (6 * torch.linalg.det(inverse))

    def gradient(points):
        corners = points[model.tets]
        return (corners[:, 1:] - corners[:, :1]).transpose(1, 2) @ inverse

    f = gradient(x)
    if row == 0:
        alpha = 1 + mu / lam
        density = .5 * mu * (f.square().sum((1, 2)) - 3) + .5 * lam * ((torch.linalg.det(f) - alpha) ** 2 - (1 - alpha) ** 2)
        return (volume * density).sum()
    f0 = gradient(start)
    change = f.transpose(1, 2) @ f - f0.transpose(1, 2) @ f0
    return (volume * damping / (2 * model.config.timestep) * change.square().sum((1, 2))).sum()


def deformed(model, scale=.02, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = model.rest + scale * torch.randn(model.rest.shape, generator=generator).to(model.rest)
    start = model.rest + .3 * scale * torch.randn(model.rest.shape, generator=generator).to(model.rest)
    return x.contiguous(), start.contiguous()


def rows(model, x, start):
    """Values [terms] and gradients [terms, N, 3] of the objective without contact."""
    values, gradients = Energy(model)._evaluate(x, x, start, cloth_pairs=None)
    return values, gradients


def test_mixed_model_layout():
    model, cloth = mixed()
    solid = len(model.rest) - cloth
    assert (cloth, solid, len(model.tets)) == (49, 64, 162)
    # Mass: cloth from the area density, tets from the volume density.
    torch.testing.assert_close(model.vertex_mass[:cloth].sum(), model.rest.new_tensor(Material().density * .3 ** 2))
    torch.testing.assert_close(model.vertex_mass[cloth:].sum(), model.rest.new_tensor(MATERIAL.density * .15 ** 3))
    # Contact surface: the 72 cloth triangles, then the 108 boundary triangles of the block with zero area.
    assert len(model.faces) == 72 + 6 * 9 * 2 and int((model.face_area > 0).sum()) == 72
    assert (model.face_area[72:] == 0).all() and model.faces[72:].min() >= cloth
    a, b, c = model.rest[model.faces[72:]].double().unbind(1)
    torch.testing.assert_close((a * torch.cross(b, c, dim=-1)).sum() / 6, a.new_tensor(.15 ** 3))     # outward
    # Bending is on the cloth; the interior vertices of the block are on no contact triangle or edge.
    assert model.bending_indices.max() < cloth
    interior = torch.ones(len(model.rest), dtype=torch.bool, device=DEVICE)
    interior[model.faces.unique()] = False
    assert int(interior.sum()) == 8 and not interior[model.edges.unique()].any()
    # The element edges hold every cloth edge and every tet edge; the objects are the cloth and the block.
    assert interior[model.element_edges].any() and len(model.element_edges) > len(model.edges)
    assert len(model.element_edges.unique(dim=0)) == len(model.element_edges) == len(model.element_edge_length)
    assert model.object_sizes == (cloth, solid)
    mu, lam = MATERIAL.lame
    torch.testing.assert_close(model.tet_materials[0], model.rest.new_tensor([mu, lam, MATERIAL.damping]))


def test_cloth_only_and_tet_only_models():
    cloth, faces = sheet(cells=4)
    model = ModelBuilder(cloth.to(DEVICE), faces.to(DEVICE)).build()
    assert model.tets is None and model.element_edges is None and model.object_sizes is None
    assert model.graph_edges()[0] is model.edges
    solid, tets = block(cells=2)
    model = ModelBuilder(solid.to(DEVICE), torch.empty((0, 3), dtype=torch.long), tets=tets.to(DEVICE)).build()
    assert model.object_sizes is None and len(model.bending_indices) == 0 and model.face_area.sum() == 0
    assert len(model.faces) == 6 * 4 * 2 and 13 not in model.faces and (model.element_edges == 13).any()
    with pytest.raises(ValueError, match="triangles"):
        ModelBuilder(solid.to(DEVICE), torch.empty((0, 3), dtype=torch.long)).build()


def test_several_bodies_have_their_own_material_and_object():
    solid, tets = block(cells=2, side=.1)
    rest = torch.cat((solid, solid + solid.new_tensor([.3, 0, 0]))).to(DEVICE)
    cells = torch.cat((tets, tets + len(solid))).to(DEVICE)
    empty = torch.empty((0, 3), dtype=torch.long)
    soft, stiff = TetMaterial(density=100., young_modulus=1e4), TetMaterial(density=1000., young_modulus=1e6)
    model = ModelBuilder(rest, empty, tets=cells).build(tet_material=[soft, stiff])
    assert model.object_sizes == (27, 27)
    torch.testing.assert_close(model.vertex_mass[27:].sum() / model.vertex_mass[:27].sum(), rest.new_tensor(10.))
    torch.testing.assert_close(model.tet_materials[-1, 0] / model.tet_materials[0, 0], rest.new_tensor(100.))
    # One object for both bodies (as scale_by "world" of SolverNeDO): one group, one material.
    model = ModelBuilder(rest, empty, tets=cells, objects=torch.zeros(54, dtype=torch.long)).build(tet_material=soft)
    assert model.object_sizes is None
    with pytest.raises(ValueError, match="consecutive"):
        ModelBuilder(rest, empty, tets=cells, objects=torch.arange(54) % 2).build()
    with pytest.raises(ValueError, match="one for each object"):
        ModelBuilder(rest, empty, tets=cells).build(tet_material=[soft, stiff, soft])
    cloth, faces = sheet(cells=2)
    with pytest.raises(ValueError, match="not to both"):
        ModelBuilder(torch.cat((solid, cloth)).to(DEVICE), (faces + len(solid) - 1).to(DEVICE), tets=tets.to(DEVICE)).build()


def test_rest_and_rigid_motion_have_no_tet_energy():
    model, _ = mixed()
    angle = .7
    rotation = model.rest.new_tensor([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
    moved = (model.rest @ rotation.T + .3).contiguous()
    force = MATERIAL.young_modulus * .05 ** 2
    for x, start in ((model.rest, model.rest), (moved, model.rest), (moved, moved)):
        values, gradients = rows(model, x, start)
        assert values[ROWS:].abs().max() < 1e-5 * MATERIAL.young_modulus * .15 ** 3
        assert gradients[ROWS:].abs().max() < 1e-5 * force


@pytest.mark.parametrize("row", [0, 1])
def test_tet_gradient_matches_finite_differences(row):
    model, cloth = mixed()
    x, start = deformed(model)
    # Move one interior vertex through its neighbours to invert tets.
    x[cloth + 21] += x.new_tensor([.08, 0, 0])
    assert (torch.linalg.det((x[model.tets][:, 1:] - x[model.tets][:, :1]).transpose(1, 2)) < 0).any()
    values, gradients = rows(model, x, start)
    assert set(model.tets.unique().tolist()) == set(range(cloth, len(model.rest)))
    assert gradients[ROWS:, :cloth].abs().max() == 0
    # Central differences of the FP64 reference energy, at every tet vertex coordinate.
    point, step = x.double(), 1e-6
    expected = torch.zeros_like(point)
    for vertex in range(cloth, len(point)):
        for axis in range(3):
            offset = torch.zeros_like(point)
            offset[vertex, axis] = step
            expected[vertex, axis] = (reference(model, point + offset, start.double(), row)
                                      - reference(model, point - offset, start.double(), row)) / (2 * step)
    torch.testing.assert_close(values[ROWS + row].double(), reference(model, point, start.double(), row), rtol=2e-4, atol=0)
    torch.testing.assert_close(gradients[ROWS + row].double(), expected, rtol=0, atol=2e-4 * expected.abs().max())
    # Central difference of the FP32 kernel value itself along one direction.
    direction = torch.zeros_like(x)
    direction[cloth:] = torch.randn((len(x) - cloth, 3), generator=torch.Generator().manual_seed(1)).to(x)
    step = 2e-4
    plus, minus = (rows(model, (x + sign * step * direction).contiguous(), start)[0][ROWS + row] for sign in (1, -1))
    slope = (gradients[ROWS + row] * direction).sum()
    torch.testing.assert_close((plus - minus) / (2 * step), slope, rtol=5e-3, atol=0)


def test_training_path_of_the_energy():
    model, cloth = mixed()
    x, start = deformed(model)
    energy = Energy(model)
    assert energy.term_names == TERM_NAMES + TET_TERM_NAMES
    values, gradients = rows(model, x, start)
    candidate = x.clone().requires_grad_()
    total, terms = energy.evaluate(candidate, x, start, cloth_pairs=None)
    assert tuple(terms) == TERM_NAMES + TET_TERM_NAMES and terms["tet_elasticity"] > 0 and terms["tet_damping"] > 0
    torch.testing.assert_close(total, values.sum())
    # The loss of training is the sum of all rows; one row gives its own derivative.
    derivative, = torch.autograd.grad(total, candidate, retain_graph=True)
    torch.testing.assert_close(derivative, gradients.sum(0), rtol=1e-5, atol=1e-6 * gradients.abs().max())
    torch.testing.assert_close(derivative, energy.gradient(x, x, start, cloth_pairs=None),
                               rtol=1e-5, atol=1e-6 * gradients.abs().max())
    for name, row in (("tet_elasticity", ROWS), ("tet_damping", ROWS + 1)):
        derivative, = torch.autograd.grad(terms[name], candidate, retain_graph=True)
        torch.testing.assert_close(derivative, gradients[row], rtol=1e-5, atol=1e-6 * gradients[row].abs().max())
        assert derivative[cloth:].abs().max() > 0 and derivative[:cloth].abs().max() == 0
    value, gradient, terms = energy.value_and_gradient(x, x, start, cloth_pairs=None)
    torch.testing.assert_close(value, values.sum())
    assert set(terms) == set(TERM_NAMES + TET_TERM_NAMES)


@pytest.fixture(scope="module")
def pool():
    """The three smoke episodes (mixed, tets only, cloth only) with a small random network."""
    config = load_config(ROOT / "configs" / "local_iso_500k.yaml")
    torch.manual_seed(0)
    network = LearnedOptimizer(**asdict(config.network)).to(DEVICE).train()
    # The output layers start at zero: give them values, so that the update and the step scales are not trivial.
    torch.nn.init.normal_(network.direction_head[-1].weight, std=.3)
    torch.nn.init.normal_(network.scale_head[-1].weight, std=.3)
    pool = scene_pool(config, network, torch.device("cuda:0"))
    with torch.no_grad():
        for name, kinds in (("mixed", dict(cloth=True, tets=True)), ("tets", dict(cloth=False, tets=True)),
                            ("cloth", dict(cloth=True, tets=False))):
            # The sheet starts in the contact band of the block: cloth-tet pairs from the first step.
            pool.episodes.append(pool.build_episode(scene(name, drop=.0015, **kinds), Material(), True))
    return pool


def test_batched_energy_has_the_tet_rows_and_a_training_path(pool):
    episodes = pool.episodes
    energy = BatchedEnergy(episodes, 1000., 1000.)
    assert energy.term_names == TERM_NAMES + TET_TERM_NAMES
    sizes = [len(e.state.positions) for e in episodes]
    current = torch.cat([e.state.positions for e in episodes])
    inertial = torch.cat([e.state.inertial for e in episodes])
    generator = torch.Generator().manual_seed(2)
    candidate = (current + 2e-3 * torch.randn(current.shape, generator=generator).to(current)).requires_grad_()
    node_ids = torch.repeat_interleave(torch.arange(3, device=DEVICE), torch.tensor(sizes, device=DEVICE))
    after, terms = energy.evaluate(candidate, inertial, current, node_ids)
    assert after.shape == (3,) and terms["tet_elasticity"][:2].min() > 0 and terms["tet_elasticity"][2] == 0
    derivative, = torch.autograd.grad(after.sum(), candidate)
    # The same rows as the single-episode energy of each episode.
    for row, (e, x, start, target, expected) in enumerate(zip(
            episodes, candidate.detach().split(sizes), current.split(sizes), inertial.split(sizes), derivative.split(sizes))):
        value, gradient, single = e.solver.energy.value_and_gradient(
            x.contiguous(), target, start, e.state.body_contact, cloth_pairs=e.state.collision_snapshot.contacts,
            body_stiffness=1000., cloth_stiffness=1000.)
        torch.testing.assert_close(after[row], value, rtol=1e-5, atol=0)
        torch.testing.assert_close(expected, gradient, rtol=1e-4, atol=1e-5 * gradient.abs().max())
        for name, item in single.items():
            torch.testing.assert_close(terms[name][row], item, rtol=1e-4, atol=1e-7 * float(value.abs()))


def test_batch_iteration_trains_through_the_tet_terms(pool):
    network, batch = pool.network, TrainingBatch(pool.network)
    stiffness = dict(body_stiffness=1000., cloth_stiffness=1000.)
    completed = batch.iterate(pool.episodes, [0, 1, 2], **stiffness)
    assert [index for index, _ in completed] == [0, 1, 2]
    mixed_result, tet_result, cloth_result = (result for _, result in completed)
    assert mixed_result.terms["tet_elasticity"] > 0 and cloth_result.terms["tet_elasticity"] == 0
    # One step scale per object: the mixed episode has two, the others one.
    assert mixed_result.history.log_scale.shape == (2, 1, 3) and tet_result.history.log_scale.shape == (1, 1, 3)
    assert mixed_result.history.log_scale[0, 0, 0] != mixed_result.history.log_scale[1, 0, 0]
    network.zero_grad(set_to_none=True)
    torch.stack([result.after for result in (mixed_result, tet_result)]).sum().backward()
    gradients = [p.grad for p in network.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients) and max(float(g.abs().max()) for g in gradients) > 0
    with torch.no_grad():
        # The single-episode path gives the same proposal as the batch.
        for index, result in completed:
            e = pool.episodes[index]
            single = e.solver.iterate(e.state, e.control, **stiffness)
            scale = (result.positions - e.state.candidate).abs().max()
            torch.testing.assert_close(single.positions, result.positions.detach(), rtol=0, atol=1e-3 * float(scale))
            torch.testing.assert_close(single.history.log_scale, result.history.log_scale.detach(), rtol=1e-4, atol=1e-4)
        # A cloth episode gets the same update with and without tet episodes in its batch.
        alone, = batch.iterate(pool.episodes, [2], **stiffness)
        scale = (alone[1].positions - pool.episodes[2].state.candidate).abs().max()
        torch.testing.assert_close(alone[1].positions, cloth_result.positions.detach(), rtol=0, atol=1e-4 * float(scale))
        assert tuple(alone[1].terms) == TERM_NAMES


def test_contact_uses_the_tet_surface_and_no_interior_vertex(pool):
    e = pool.episodes[0]
    model, cloth = e.solver.model, e.solver.object_sizes[0]
    assert isinstance(e.solver.detector, SurfaceDetector)
    interior = torch.ones(len(model.rest), dtype=torch.bool, device=DEVICE)
    interior[model.faces.unique()] = False
    assert int(interior.sum()) == 27
    pairs = e.state.collision_snapshot.contacts
    cloth_faces = int((model.face_area > 0).sum())
    vertex_on_tet = (pairs.vertex_ids < cloth) & (pairs.face_ids >= cloth_faces)
    tet_on_cloth = (pairs.vertex_ids >= cloth) & (pairs.face_ids < cloth_faces)
    assert vertex_on_tet.any() and tet_on_cloth.any() and not interior[pairs.vertex_ids].any()
    edges = model.edges[pairs.first_edge_ids].min(1).values < cloth, model.edges[pairs.second_edge_ids].min(1).values < cloth
    assert (edges[0] != edges[1]).any()
    # Self-contact of the block: squash it so that opposite faces and interior vertices are within the radius.
    x = model.rest.clone()
    x[cloth:, 1] *= .05
    contacts = e.solver.detector.detect(x.contiguous(), .02)
    self_contact = (contacts.vertex_ids >= cloth) & (contacts.face_ids >= cloth_faces)
    assert self_contact.any() and not interior[contacts.vertex_ids].any()
    assert (model.faces[contacts.face_ids] != contacts.vertex_ids[:, None]).all()
    # The body collider acts on the bottom vertices of the block; the cloth contact has a value and a force.
    state = e.state
    low = state.positions[:, 1] < .002
    assert low.any() and (low.nonzero() >= cloth).all()
    values, gradients = e.solver.energy._evaluate(
        state.positions, state.inertial, state.positions, state.body_contact, cloth_pairs=pairs,
        body_stiffness=1000., cloth_stiffness=1000.)
    assert values[TERM_NAMES.index("body_contact")] > 0 and gradients[TERM_NAMES.index("body_contact"), low].abs().max() > 0
    assert values[TERM_NAMES.index("cloth_contact")] > 0
    force = gradients[TERM_NAMES.index("cloth_contact")]
    assert force[:cloth].abs().max() > 0 and force[cloth:].abs().max() > 0 and force[interior].abs().max() == 0


def test_edge_guard_reads_the_element_edges(pool):
    model = pool.episodes[0].solver.model
    interior = torch.ones(len(model.rest), dtype=torch.bool, device=DEVICE)
    interior[model.faces.unique()] = False
    x = torch.stack((model.rest, model.rest))
    x[1, interior.nonzero()[0, 0]] += .5
    ratios = model.edge_ratios(x)
    assert ratios.shape == (2, len(model.element_edges))
    torch.testing.assert_close(ratios[0], torch.ones_like(ratios[0]))
    assert ratios[1].max() > 4 and int((ratios[1] > 4).sum()) >= 6


@pytest.mark.parametrize("options", [dict(), dict(dat=True), dict(collision_broad_phase="hash_grid")])
def test_solver_step_in_evaluation_mode(pool, options):
    """Capture the tet and mixed-object iteration path and compare it with eager execution."""
    torch.manual_seed(19)
    network = LearnedOptimizer(**asdict(replace(pool.config.network, history_window=3))).to(DEVICE).eval()
    torch.nn.init.normal_(network.direction_head[-1].weight, std=0.01)
    for e in pool.episodes[:2]:
        solver = SolverLearned(e.solver.model, network, e.sequence.body_faces.to(DEVICE),
                               config=replace(pool.config.solver, iterations=3, **options))
        state = State(e.sequence.initial_positions.to(DEVICE), e.sequence.initial_velocity.to(DEVICE))
        terms = solver.step(state, e.control)
        assert state.frame == 1 and solver.iteration_graph is not None
        eager = SolverLearned(e.solver.model, network, e.sequence.body_faces.to(DEVICE),
                              config=replace(solver.config, cuda_graph=False))
        reference = State(e.sequence.initial_positions.to(DEVICE), e.sequence.initial_velocity.to(DEVICE))
        eager.step(reference, e.control)
        torch.testing.assert_close(state.positions, reference.positions)
        torch.testing.assert_close(state.velocity, reference.velocity)
        # Parallel force accumulation can change FP32 rounding. Check accepted moves separately.
        actual = state.history.older.unflatten(-1, (-1, 6))
        expected = reference.history.older.unflatten(-1, (-1, 6))
        torch.testing.assert_close(actual[..., :3], expected[..., :3], atol=5e-5, rtol=1e-4)
        torch.testing.assert_close(actual[..., 3:], expected[..., 3:], atol=1e-7, rtol=1e-5)
        assert set(terms) == set(TERM_NAMES + TET_TERM_NAMES) and all(math.isfinite(value) for value in terms.values())


def test_sequence_keeps_its_constructor_and_its_checkpoint_fields(pool):
    sequence = pool.episodes[2].sequence
    assert sequence.tets is None and sequence.objects is None
    record = cpu_fields(pool.episodes[0].sequence)
    restored = Sequence(**record)
    assert torch.equal(restored.tets, pool.episodes[0].sequence.tets) and restored.metadata["tet_material"]["density"] == 200.


def test_tets_match_the_inference_solver():
    """Same mesh and state: masses, surface, graph, groups, rest frames and tet force of SolverNeDO."""
    newton = pytest.importorskip("newton")
    import numpy as np
    import warp as wp
    sys.path.insert(0, str(ROOT.parent))
    from newton_neural._src.nedo import kernels as K
    from newton_neural._src.nedo.deformable import element_edges, object_groups, rest_frames
    from newton_neural._src.nedo.network import Graph
    from leco._src.nn.features import MeshGraph
    from leco._src.nn.local_frame import local_frames, with_rest_frames

    config = PhysicsConfig(timestep=1 / 300)
    model, cloth = mixed(config=config)
    cloth_faces = int((model.face_area > 0).sum())
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y)
    common = dict(pos=wp.vec3(0.0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0.0))
    builder.add_cloth_mesh(vertices=model.rest[:cloth].cpu().numpy(), indices=model.faces[:cloth_faces].cpu().numpy().flatten(),
                           density=Material().density, **common)
    mu, lam = MATERIAL.lame
    builder.add_soft_mesh(vertices=model.rest[cloth:].cpu().numpy(), indices=(model.tets - cloth).cpu().numpy().flatten(),
                          density=MATERIAL.density, k_mu=mu, k_lambda=lam, k_damp=MATERIAL.damping, **common)
    inference = builder.finalize(device="cuda:0")
    report = {}

    def close(name, value, expected, tolerance):
        value, expected = torch.as_tensor(value, device=DEVICE).double(), torch.as_tensor(expected, device=DEVICE).double()
        report[name] = float((value - expected).abs().max() / expected.abs().max())
        assert report[name] <= tolerance, (name, report[name])

    close("mass", model.vertex_mass, wp.to_torch(inference.particle_mass), 1e-5)
    assert torch.equal(model.faces, wp.to_torch(inference.tri_indices).long())
    assert torch.equal(model.tets, wp.to_torch(inference.tet_indices).long())
    close("tet_poses", model.tet_dm_inverse, wp.to_torch(inference.tet_poses), 1e-5)
    close("tet_materials", model.tet_materials, wp.to_torch(inference.tet_materials), 1e-6)
    assert np.array_equal(model.element_edges.cpu().numpy(), element_edges(inference))
    groups = torch.repeat_interleave(torch.arange(2), torch.tensor(model.object_sizes))
    assert np.array_equal(groups.numpy(), object_groups(inference))
    # The graph of the network as SolverLearned builds it, and the frames of the vertices.
    pairs, loops = model.graph_edges()[0], torch.arange(len(model.rest), device=DEVICE).expand(2, -1)
    graph = MeshGraph.build(torch.cat((pairs.T, pairs.T.flip(0), loops), dim=1), len(model.rest), rest=model.rest)
    graph = with_rest_frames(graph, model.rest, model.faces, 1)
    expected = Graph(torch.as_tensor(element_edges(inference)), len(model.rest), groups.to(DEVICE), ~model.pinned)
    assert torch.equal(graph.edges[0], expected.source) and torch.equal(graph.edges[1], expected.target)
    assert torch.equal(graph.row_ptr, expected.row_ptr)
    frame = rest_frames(wp.to_torch(inference.particle_q), wp.to_torch(inference.tri_indices).long(), 1).contiguous()
    close("rest_frames", graph.rest_frame, frame, 1e-6)
    x, _ = deformed(model, scale=.02)
    fitted = torch.zeros_like(frame)
    wp.launch(K.fit_local_frames, dim=len(x), inputs=[
        wp.from_torch(x, dtype=wp.vec3), wp.from_torch(expected.source.int()), wp.from_torch(expected.row_ptr.int()),
        wp.from_torch(graph.rest_edge, dtype=wp.vec3), wp.from_torch(frame, dtype=wp.mat33)],
        outputs=[wp.from_torch(fitted, dtype=wp.mat33)], device="cuda:0")
    close("local frames", local_frames(x, graph), fitted, 1e-5)
    for scale in (1e-3, .02, .2):
        x, start = deformed(model, scale=scale)
        _, gradients = rows(model, x, start)
        force = wp.zeros(len(x), dtype=wp.vec3, device="cuda:0")
        wp.launch(K.accumulate_tet_force, dim=inference.tet_count, inputs=[
            config.timestep, wp.from_torch(x, dtype=wp.vec3), wp.from_torch(start, dtype=wp.vec3),
            inference.tet_indices, inference.tet_poses, inference.tet_materials], outputs=[force], device="cuda:0")
        close(f"tet force, displacement {scale}", -gradients[ROWS:].sum(0), wp.to_torch(force), 2e-4)
        without = wp.to_torch(inference.tet_materials).clone()
        without[:, 2] = 0
        force.zero_()
        wp.launch(K.accumulate_tet_force, dim=inference.tet_count, inputs=[
            config.timestep, wp.from_torch(x, dtype=wp.vec3), wp.from_torch(start, dtype=wp.vec3),
            inference.tet_indices, inference.tet_poses, wp.from_torch(without)], outputs=[force], device="cuda:0")
        close(f"elastic force, displacement {scale}", -gradients[ROWS], wp.to_torch(force), 2e-4)
    print("\nrelative differences to SolverNeDO (max abs difference / max abs value):")
    for name, value in report.items():
        print(f"  {name}: {value:.2e}")
    print("  kernels from", K.__file__)


@torch.no_grad()
def test_surface_grid_replay(pool):
    """The surface grid uses local vertex indices. The energy needs full indices."""
    from leco._src.solver.fixed_step import FixedStep  # noqa: PLC0415

    cfg = replace(pool.config.solver, iterations=4, collision_broad_phase="hash_grid",
                  dat=True, dat_mode="incremental", collision_detection="dynamic")
    network = LearnedOptimizer(**asdict(replace(pool.config.network, history_window=3))).to(DEVICE).eval()
    torch.nn.init.normal_(network.direction_head[-1].weight, std=0.01)
    for episode in pool.episodes[:2]:
        model, control = episode.solver.model, episode.control
        faces = episode.sequence.body_faces.to(DEVICE)
        solver = SolverLearned(model, network, faces, config=cfg)
        state = State(model.rest.clone(), torch.zeros_like(model.rest))
        step = FixedStep(solver, state, control)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step.record()
        graph.replay()
        assert step.frame.item() == 1
        pairs = solver.detect(state.positions).contacts
        count = step.work.pair_counts[0].item()
        assert count == len(pairs.vertex_ids)
        packed = step.work.pairs
        assert set(zip(packed.vertex_ids[:count].tolist(), packed.face_ids[:count].tolist(), strict=True)) == set(
            zip(pairs.vertex_ids.tolist(), pairs.face_ids.tolist(), strict=True))
        eager = SolverLearned(model, network, faces, config=replace(cfg, cuda_graph=False))
        eager.step(state, control, compute_energy=False)
        torch.testing.assert_close(state.positions, step.state.positions)
        torch.testing.assert_close(state.velocity, step.state.velocity)
