# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test distributed sample weighting with two CPU ranks, including a rank with no valid samples."""

import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from leco._src.training.placement import reduce_samples


def worker(rank, store):
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        model = torch.nn.Linear(1, 1)
        for contributions, expected in [([6.0, 3.0], 3.0), ([6.0, None], 2.0), ([None, None], None)]:
            model.zero_grad(set_to_none=True)
            value = contributions[rank]
            if value is not None:
                model.weight.grad = torch.tensor([[value]])
            finite, update = reduce_samples(model, value is not None, 3)
            assert finite and update == (expected is not None)
            assert model.bias.grad is None
            if update:
                torch.testing.assert_close(model.weight.grad, torch.tensor([[expected]]))
        model.weight.grad = torch.tensor([[float("nan") if rank == 0 else 1.0]])
        assert reduce_samples(model, True, 3) == (False, False)
    finally:
        dist.destroy_process_group()


class TestPlacement(unittest.TestCase):
    def test_weighting(self):
        with tempfile.TemporaryDirectory() as folder:
            mp.spawn(worker, args=((Path(folder) / "store").as_uri(),), nprocs=2)
