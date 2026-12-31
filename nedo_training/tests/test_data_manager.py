# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check data selection and retries without running the optimizer or loading the asset cache."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from leco._src.config import DataConfig, load_config
from leco._src.sim.model import PhysicsConfig
from leco._src.training.data_manager import DataManager, SomaDataManager, make_data_manager
from leco._src.training.placement import local_config
from leco._src.training.quality import UnsafeStart
from nedo_placement import load_plan


@pytest.mark.parametrize("root, expected", [(None, DataManager), ("unused", SomaDataManager)])
def test_procedural_only_uses_recipe_policy(root, expected):
    config = DataConfig(soma_root=root, unit_test_probability=1.0)
    manager = make_data_manager(config, 317, PhysicsConfig())
    assert type(manager) is expected
    assert manager.dataset.garments is None
    assert manager.dataset.unit_tests is not None
    assert manager.checkpoint() == {"motion_queue": [], "quality": {}}


@pytest.mark.parametrize(
    "source, reason, failures, draws",
    [("soma_v3", "stored_energy", 8, 2), ("soma_v3", "contact", 1, 2), ("unit_test", "stored_energy", 2, 3)],
)
def test_retry_keeps_source_and_schedule(source, reason, failures, draws):
    generator = torch.Generator()
    dataset = Mock()
    sampler = dataset.choose_source.return_value
    sampler.sample.side_effect = lambda *args, **kwargs: SimpleNamespace(source=source)
    manager = SomaDataManager(dataset)
    episode = SimpleNamespace(sequence=SimpleNamespace(source=source))
    build = Mock(side_effect=[UnsafeStart(reason) for _ in range(failures)] + [episode])
    assert manager.sample_episode(generator, 32, 0.003, build) is episode
    dataset.choose_source.assert_called_once_with(generator)
    assert sampler.sample.call_count == draws
    for args, kwargs in sampler.sample.call_args_list:
        assert args == (generator,) and kwargs == {"steps": 32, "dt": 0.003}
    assert manager.quality == {"rejected_" + reason: failures, "accepted_" + source: 1}


def test_resume_copies_queue_and_counts_and_reads_legacy_state():
    saved = {"motion_queue": [3, 5], "quality": {"rejected_contact": 1}}
    manager = SomaDataManager(SimpleNamespace(), saved=saved)
    manager.dataset.queue.pop()
    manager.quality["rejected_contact"] += 1
    assert saved == {"motion_queue": [3, 5], "quality": {"rejected_contact": 1}}
    assert manager.checkpoint() == {"motion_queue": [3], "quality": {"rejected_contact": 2}}
    old = DataManager(SimpleNamespace(), saved={"motion_queue": [1]})
    assert old.dataset.queue == [1] and not old.quality


def test_rejected_proposals_are_counted_only_with_v3():
    old, new = DataManager(Mock()), SomaDataManager(Mock())
    for manager in (old, new):
        assert manager.screen_completed([], [], selected_count=2, max_edge_ratio=3.0) == []
    assert not old.quality
    assert new.quality == {"invalid_proposal": 2}


def test_world_plan_preserves_soma_recipe():
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs/deformable_v3.yaml")
    ranks = load_plan(root / "nedo_placement/examples/deformable.json", workers=2)
    for rank in ranks:
        local = local_config(config, rank)
        assert local.data == config.data and local.data.soma_root
        assert local.train.environment_slots == rank.items["slots"]
        assert local.train.sequence_mean_samples == rank.items["samples"]
        with_static = local_config(config, replace(rank, items={**rank.items, "static": 1}))
        assert with_static.train.static_body_slots == 1 and with_static.data == config.data


def test_repeated_bad_starts_fail_instead_of_switching_sources():
    dataset = Mock()
    manager = SomaDataManager(dataset)
    with pytest.raises(RuntimeError, match="32 draws"):
        manager.sample_episode(torch.Generator(), 128, 1 / 300, Mock(side_effect=UnsafeStart("contact")))
    assert dataset.choose_source.call_count == 1
    assert dataset.choose_source.return_value.sample.call_count == 32
    assert manager.quality == {"rejected_contact": 32}
