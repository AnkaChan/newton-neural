"""Smoke test of tetrahedral bodies in the training path.

Three episodes run in one training batch for 30 physical steps of 1/300 s:
  mixed: a cloth sheet falls on a tet block that rests on a kinematic ground box,
  tets:  a tet block is dropped on the ground box,
  cloth: the cloth sheet falls on the ground box (an episode without tets in the same batch).
The script prints the residual norm (gradient of the objective over the free vertices) and the energy terms
of each step. The iterations of the first step run with autograd, as in training.

    python tools/smoke_tets.py                      # the weight that newton-neural ships
    python tools/smoke_tets.py --weights <weights_500000.pt>
"""

import argparse
from dataclasses import asdict
import itertools
from pathlib import Path

import torch

from leco._src.config import load_config, resolve_device
from leco._src.data.sequence import Sequence
from leco._src.nn.network import LearnedOptimizer
from leco._src.sim.model import Material
from leco._src.training.batch import TrainingBatch
from leco._src.training.data_manager import DataManager
from leco._src.training.pool import EpisodePool

ROOT = Path(__file__).resolve().parents[1]


def block(cells=4, side=0.2):
    """A cube of `cells`^3 cells with six tets of positive volume per cell (Kuhn triangulation), corner at 0."""
    n = cells + 1
    grid = torch.stack(torch.meshgrid(*(torch.arange(n),) * 3, indexing="ij"), -1).reshape(-1, 3)
    tets = []
    for cell in itertools.product(range(cells), repeat=3):
        for order in itertools.permutations(range(3)):
            corners = [list(cell)]
            for axis in order:
                corners.append(corners[-1].copy())
                corners[-1][axis] += 1
            ids = [(c[0] * n + c[1]) * n + c[2] for c in corners]
            even = round(torch.linalg.det(torch.eye(3)[list(order)]).item()) > 0
            tets.append(ids if even else [ids[0], ids[2], ids[1], ids[3]])
    return grid.float() * side / cells, torch.tensor(tets)


def sheet(cells=16, side=0.3):
    """A horizontal square sheet in the plane y = 0, centred at the origin."""
    n = cells + 1
    i, j = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    vertices = torch.stack((i, torch.zeros_like(i), j), -1).reshape(-1, 3).float() * side / cells
    a = (i[:-1, :-1] * n + j[:-1, :-1]).flatten()
    faces = torch.cat((torch.stack((a, a + 1, a + n), -1), torch.stack((a + 1, a + n + 1, a + n), -1)))
    return vertices - vertices.new_tensor([side / 2, 0, side / 2]), faces


def box(half=0.5, depth=0.1):
    """A closed box with outward triangles; its top is the plane y = 0."""
    vertices = torch.tensor([[x, y, z] for x in (-half, half) for y in (-depth, 0.) for z in (-half, half)])
    quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    return vertices, torch.tensor([[q[a], q[b], q[c]] for q in quads for a, b, c in ((0, 1, 2), (0, 2, 3))])


def scene(name, *, cloth, tets, steps=40, dt=1 / 300, gap=0.0015, drop=0.02, tet_material=None):
    """A Sequence with a static ground box. The block rests on the ground (mixed) or is dropped (tets only)."""
    parts, faces, cells, top = [], torch.empty((0, 3), dtype=torch.long), None, 0.
    if cloth and tets:
        top = 0.2 + gap
    if cloth:
        vertices, faces = sheet()
        parts.append(vertices + vertices.new_tensor([0, top + (drop if tets else 0.05), 0]))
    if tets:
        vertices, cells = block()
        cells = cells + sum(len(p) for p in parts)
        parts.append(vertices + vertices.new_tensor([-0.1, gap if cloth else drop, -0.1]))
    rest = torch.cat(parts)
    ground, ground_faces = box()
    return Sequence(
        name=name, source="smoke_tets", rest=rest, faces=faces, initial_positions=rest.clone(),
        initial_velocity=torch.zeros_like(rest), body_frames=ground.expand(steps + 1, -1, -1),
        body_faces=ground_faces, pin_mask=torch.zeros(len(rest), dtype=torch.bool), pin_frames=None,
        dt=dt, source_dt=dt, num_steps=steps, tets=cells,
        metadata=dict(garment=name, tet_material=tet_material or dict(density=200., young_modulus=5e4, poisson_ratio=.3, damping=1.)))


def scene_pool(config, network, device):
    """An EpisodePool for build_episode and accept_many only: it has no garment dataset and cannot reset."""
    pool = EpisodePool.__new__(EpisodePool)
    pool.data_manager = DataManager(None)
    pool.config, pool.network, pool.device = config, network, device
    pool.episodes, pool.resets, pool._builder_cache, pool._pending, pool._defer_preparation = [], 0, {}, [], False
    return pool


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "local_iso_500k.yaml")
    parser.add_argument("--weights", type=Path, default=ROOT.parent / "newton_neural/_src/nedo/weights/nedo_deformable.pt",
                        help="a training weight (key 'network') or a packaged weight (key 'state')")
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()
    config, device = load_config(args.config), resolve_device()
    saved = torch.load(args.weights, map_location="cpu", weights_only=False)
    network = LearnedOptimizer(**asdict(config.network)).to(device).train()
    network.load_state_dict(saved["network"] if "network" in saved else saved["state"])
    scale = saved.get("contact_scale", 1.)
    stiffness = dict(body_stiffness=config.physics.body_contact_stiffness * scale,
                     cloth_stiffness=config.physics.cloth_contact_stiffness * scale)
    pool, batch = scene_pool(config, network, device), TrainingBatch(network)
    with torch.no_grad():
        for name, kinds in (("mixed", dict(cloth=True, tets=True)), ("tets", dict(cloth=False, tets=True)),
                            ("cloth", dict(cloth=True, tets=False))):
            pool.episodes.append(pool.build_episode(scene(name, **kinds), Material(), True))
    for e in pool.episodes:
        model = e.solver.model
        print(f"{e.sequence.name}: vertices {len(model.rest)}, cloth triangles {int((model.face_area > 0).sum())}, "
              f"tets {0 if model.tets is None else len(model.tets)}, contact triangles {len(model.faces)}, "
              f"objects {e.solver.object_sizes}, mass {float(model.vertex_mass.sum()):.4f} kg")

    def residual(e, positions):
        state = e.state
        gradient = e.solver.energy.gradient(positions, state.inertial, state.positions, state.body_contact,
                                            cloth_pairs=state.collision_snapshot.contacts, **stiffness)
        parts = gradient[~e.solver.model.pinned].split(e.solver.object_sizes)
        return [float(part.norm()) for part in parts]

    selected, finite = list(range(len(pool.episodes))), True
    for step in range(args.steps):
        start = [residual(e, e.state.candidate) for e in pool.episodes]
        for iteration in range(config.solver.iterations):
            with torch.set_grad_enabled(step == 0):
                completed = batch.iterate(pool.episodes, selected, **stiffness)
                if len(completed) != len(selected):
                    raise SystemExit(f"step {step + 1}, iteration {iteration + 1}: an episode gave a value that is not finite")
                if step == 0:
                    network.zero_grad(set_to_none=True)
                    torch.stack([result.after for _, result in completed]).sum().backward()
                    norm = torch.stack([p.grad.norm() for p in network.parameters() if p.grad is not None]).norm()
                    finite &= bool(torch.isfinite(norm))
                    if iteration in (0, config.solver.iterations - 1):
                        print(f"step 1, iteration {iteration + 1}: loss gradient norm over the network parameters {float(norm):.4e}")
            last = iteration == config.solver.iterations - 1
            if last:
                for (index, result), first in zip(completed, start):
                    e, positions = pool.episodes[index], result.positions.detach()
                    end = residual(e, positions)
                    ratios = e.solver.model.edge_ratios(positions)
                    terms = {name: float(value.detach()) for name, value in result.terms.items()}
                    finite &= all(torch.isfinite(torch.tensor(list(terms.values()) + end)).tolist())
                    if float((ratios > config.train.max_edge_ratio).float().mean()) > config.train.max_bad_edge_fraction:
                        raise SystemExit(f"step {step + 1}: the edge-ratio guard rejects episode {e.sequence.name}")
                    print(f"step {step + 1:2d} {e.sequence.name:5s} residual per object start "
                          + " ".join(f"{v:.3e}" for v in first) + " end " + " ".join(f"{v:.3e}" for v in end)
                          + f" | max edge ratio {float(ratios.max()):.3f} | lowest y {float(positions[:, 1].min()):+.4f} | "
                          + " ".join(f"{name} {value:.4e}" for name, value in terms.items() if value != 0))
            with torch.no_grad(), pool.batch_preparation():
                pool.accept_many(completed, 0)
    print("all values finite:", finite)
    if not finite:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
