"""Inference self-contact settings must be independent of the training recipe."""

from pathlib import Path

import pytest
from leco._src.config import load_config
from leco._src.inference import inference_solver_config


@pytest.mark.parametrize("version", [2, 3])
def test_dat_default(version):
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / f"deformable_v{version}.yaml")
    solver = inference_solver_config(config.solver)
    assert solver.dat and solver.dat_mode == "incremental" and solver.collision_detection == "dynamic"
    assert not config.solver.dat
    assert not inference_solver_config(solver, self_contact_dat=False).dat
