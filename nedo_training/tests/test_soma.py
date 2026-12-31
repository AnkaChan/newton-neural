"""Check data isolation, onset interpolation, load screening and per-object collapse detection."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from leco._src.config import DataConfig, load_config
from leco._src.data.mixed import MixedDataset
from leco._src.data.soma import interpolate
from leco._src.data.unit_tests import UnitTestDataset, _Scene
from leco._src.nn.network import LearnedOptimizer
from leco._src.sim.model import PhysicsConfig
from leco._src.training.batch import TrainingBatch
from leco._src.training.data_manager import SomaDataManager
from leco._src.training.pool import EpisodePool
from leco._src.training.quality import UnsafeStart, collapsed, screen_start

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_v3_recipe_isolated():
    old, new = (load_config(CONFIGS / f"deformable_v{v}.yaml") for v in [2, 3])
    assert old.data.soma_root is None and old.data.tet_root and old.data.gripper_root
    assert new.data.soma_root and not new.data.tet_root and not new.data.gripper_root
    assert old.network == new.network and old.solver == new.solver and old.physics == new.physics
    assert new.train.initial_checkpoint is None
    with pytest.raises(ValueError):
        replace(new.data, tet_root=old.data.tet_root)


def test_soma_no_legacy_assets(tmp_path):
    faces = np.array([[0, 1, 2]])
    rest = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    np.save(tmp_path / "faces.npy", faces)
    np.savez(tmp_path / "top.npz", rest=rest, faces=faces, pinned=np.array([True, False, False]), anchors=np.array([0]))
    frames = rest[None] + np.arange(27, dtype=np.float32)[:, None, None] / 30
    np.save(tmp_path / "motion.npy", frames)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()}
    data = {
        "format": "soma-v3",
        "source": {"fps": 30},
        "files": hashes,
        "designs": [{"body": "b", "file": "top.npz", "label": "tee", "family": "top"}],
        "clips": [{"file": "motion.npy", "body": "b", "start": 12}],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(data))
    cfg = DataConfig(soma_root=str(tmp_path))
    dataset = MixedDataset(cfg, 7, PhysicsConfig())
    seq = dataset.sample(torch.Generator(), steps=128, dt=1 / 150)
    assert seq.source == "soma_v3" and seq.num_steps == 128
    assert torch.equal(seq.initial_positions, seq.rest) and not seq.initial_velocity.any()
    assert torch.equal(seq.pins_at(0), seq.rest[seq.pin_mask])
    torch.testing.assert_close(seq.body_at(10), torch.from_numpy(frames[1]))
    torch.testing.assert_close(seq.pins_at(10), seq.body_at(10)[:1])
    assert float(seq.body_at(1)[0, 0]) < 1 / 150
    with pytest.raises(ValueError):
        interpolate(torch.from_numpy(frames), 131, 1 / 150)
    (tmp_path / "motion.npy").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Corrupt"):
        MixedDataset(cfg, 7, PhysicsConfig())


def test_overburden_and_impact():
    cfg = DataConfig(soma_root="unused", unit_test_tet_stiffness_range=[0.01, 10000])
    ds = UnitTestDataset(cfg, 1, PhysicsConfig())
    scene = _Scene(np.random.default_rng(42), 16, 1 / 300, 0.002, 9.81)
    scene.info["support_y"] = 0.0
    tet = np.array([[0, 1, 2, 3]])
    for scale, y in [(0.04, 0.01), (0.18, 0.1)]:
        rest = np.vstack([np.zeros(3), np.eye(3)]) * scale
        scene.solid(
            "tet",
            rest,
            tet,
            rest + np.array([0, y, 0]),
            [0, -2, 0],
            {"density": 1000, "young_modulus": 500, "poisson_ratio": 0.3, "damping": 0.1},
            0.1,
        )
    assert ds._load_screen(scene)
    first, second = scene.info["solids"]
    assert first["mass_above"] == pytest.approx(0.18**3 * 1000 / 6)
    assert first["young_modulus"] > 500 and second["mass_above"] == 0
    for s, m in zip(scene.solids, scene.info["solids"], strict=False):
        assert s["material"]["young_modulus"] == m["young_modulus"]
        assert m["gravity_load"] <= 0.1 and 0 < m["impact_load"] <= 0.1


def test_small_collapsed_object_cannot_hide():
    tetra = torch.cat([torch.zeros(1, 3), torch.eye(3)])
    rest = torch.cat([tetra, 10 * tetra])
    model = SimpleNamespace(rest=rest, tets=torch.arange(8).reshape(2, 4))
    seq = SimpleNamespace(faces=[], metadata={"solids": [{"tets": 1}, {"tets": 1}]})
    x = rest.repeat(4, 1, 1)
    x[1, 3] *= 0.5
    x[2, 3] *= -1
    x[3, 0] = torch.nan
    assert collapsed(model, seq, x).tolist() == [False, True, True, True]


def test_small_crumpled_panel_cannot_hide():
    tri = torch.eye(3)
    rest = torch.cat([tri, 10 * tri])
    model = SimpleNamespace(faces=torch.arange(6).reshape(2, 3), face_area=torch.tensor([1.0, 100.0]) * 3**0.5 / 2)
    seq = SimpleNamespace(rest=rest, faces=model.faces, metadata={"pieces": [{"vertices": 3}, {"vertices": 3}]})
    x = rest.repeat(2, 1, 1)
    x[1, :3] *= 0.3
    assert collapsed(model, seq, x).tolist() == [False, True]


def test_restack_preserves_gaps_and_material_identity():
    ds = UnitTestDataset(DataConfig(soma_root="unused"), 2, PhysicsConfig())
    scene = _Scene(np.random.default_rng(42), 16, 1 / 300, 0.002, 9.81)
    tet = np.array([[0, 1, 2, 3]])
    for scale, y in [(0.04, 0.01), (0.18, 0.1)]:
        rest = np.vstack([np.zeros(3), np.eye(3)]) * scale
        scene.solid(
            str(scale),
            rest,
            tet,
            rest + np.array([0, y, 0]),
            [0, -2, 0],
            {"density": 1000, "young_modulus": 500, "poisson_ratio": 0.3, "damping": 0.1},
            0.1,
        )
    ds._balance_stack(scene, np.array([0.0, 1.0, 0.0]))
    assert scene.info["stack_order"] == [1, 0]
    assert [s["name"] for s in scene.info["solids"]] == ["0.18", "0.04"]
    low, high = [s["positions"][:, 1] for s in scene.solids]
    np.testing.assert_allclose([low.min(), high.min() - low.max(), high.max()], [0.01, 0.05, 0.28])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The physical energy requires CUDA")
def test_soma_mixed_forward_backward_and_resume():

    cfg = load_config(CONFIGS / "deformable_v3.yaml")
    if not (Path(cfg.data.soma_root) / "manifest.json").exists():
        pytest.skip("SOMA v3 cache is optional for unit tests")
    torch.manual_seed(cfg.seed)
    net = LearnedOptimizer(**asdict(cfg.network)).cuda()
    gen = torch.Generator().manual_seed(cfg.seed)
    pool = EpisodePool(cfg, net, "cuda", gen)
    assert isinstance(pool.data_manager, SomaDataManager)
    episodes = pool.episodes
    assert {e.sequence.source for e in episodes} == {"unit_test", "soma_v3"}
    garment = next(e for e in episodes if e.sequence.source == "soma_v3")
    assert garment.sequence.metadata["start_quality"]["onset_gap_m"] >= 0
    batch = TrainingBatch(net)
    selected = list(range(len(episodes)))
    completed = batch.iterate(episodes, selected, body_stiffness=1000.0, cloth_stiffness=1000.0)
    completed = pool.screen_completed(completed, selected_count=len(selected))
    assert len(completed) == len(selected)
    torch.stack([result.after for _, result in completed]).sum().backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads and all(g.isfinite().all() for g in grads)
    pool.accept_many(completed, 1)
    saved = pool.checkpoint()
    restored = EpisodePool(cfg, net, "cuda", gen, saved=saved)
    assert restored.dataset.queue == pool.dataset.queue and restored.quality == pool.quality
    for original, copy in zip(pool.episodes, restored.episodes, strict=False):
        torch.testing.assert_close(original.state.candidate, copy.state.candidate)
        assert original.sequence.metadata == copy.sequence.metadata
    # Deliberately break a single edge and check both the initial and pre-backward guards.
    garment.state.positions[0, 0] += 1
    with pytest.raises(UnsafeStart):
        screen_start(garment)
    garment.state.iteration = garment.solver.config.iterations - 1
    index = next(i for i, e in enumerate(episodes) if e is garment)
    assert not pool.screen_completed([(index, SimpleNamespace(positions=garment.state.positions))])


def test_default_training_source_and_legacy_resume(monkeypatch, tmp_path):
    import train  # noqa: PLC0415

    calls = []
    monkeypatch.setenv("NEDO_DATASETS", str(tmp_path))
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr("leco._src.training.runner.train", lambda cfg, *args, **kwargs: calls.append(cfg))
    monkeypatch.setattr("sys.argv", ["train.py"])
    train.main()
    assert calls[-1].data.soma_root == str(tmp_path / "nedo-soma-v3")
    assert calls[-1].train.timestep_range == [1 / 600, 1 / 150]
    legacy = ["train.py", "--config", str(CONFIGS / "deformable_v2.yaml")]
    monkeypatch.setattr("sys.argv", legacy)
    with pytest.raises(SystemExit):
        train.main()
    monkeypatch.setattr("sys.argv", [*legacy, "--resume", "old.pt"])
    train.main()
    assert len(calls) == 2 and calls[-1].data.soma_root is None
