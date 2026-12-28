# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare all training frames and native MJWarp objective evaluations against independent dense calculations."""

import os
import sys
from pathlib import Path

import numpy as np
import torch
import warp as wp
from adapters import reduced_window
from joint_optimizer import SharedJointOptimizer
from scene import TASKS


def main():
    import mujoco as mj

    wp.init()
    torch.manual_seed(1228)
    device = wp.get_device("cuda:0")
    with (
        torch.no_grad(),
        wp.ScopedDevice(device),
        torch.cuda.stream(wp.stream_to_torch(wp.get_stream(device))),
    ):
        net = SharedJointOptimizer(
            [("free",)],
            os.environ.get("G2_CHECKPOINT"),
            width=128,
            mlp_width=192,
            absolute_scale=True,
            previous_scale=True,
            scale_by="embodiment",
        ).weights.cuda()
        rng = np.random.default_rng(188)
        for key in sys.argv[2:] or TASKS:
            path = Path(sys.argv[1]) / key
            with np.load(path / "train.npz") as file:
                seq = rng.permutation(len(file["counts"]))
            w = reduced_window(path, net, device, seq)
            p = w.shadow
            maxdiff = np.zeros(2)
            for phase in range(12):
                indices = (np.arange(len(seq)) + phase) % 12
                stage = torch.as_tensor(indices, device="cuda")
                w.load(stage, torch.ones_like(stage, dtype=torch.bool))
                d = p.mjw_data

                def unroll(a):
                    return wp.to_torch(a).cpu().numpy()

                prior = p._acceleration.clone()
                with np.load(path / "train.npz") as stored:
                    ids = seq * 12 + indices
                    for name in (
                        "M",
                        "ne",
                        "nf",
                        "nefc",
                        "qpos",
                        "qacc_warmstart",
                        "qacc_smooth",
                        "qfrc_smooth",
                    ):
                        np.testing.assert_array_equal(unroll(getattr(d, name)), stored[name][ids])
                    counts = stored["nefc"]
                    first = (counts.cumsum() - counts)[ids]
                    for name in ("J", "D", "aref", "frictionloss", "type"):
                        values = unroll(getattr(d.efc, name))
                        if name == "J" and p.mjw_model.is_sparse:
                            values = values[:, 0, : w.indices.shape[2] * p.mj_model.nv].reshape(
                                len(seq), -1, p.mj_model.nv
                            )
                        elif name == "J":
                            values = values[:, :, : p.mj_model.nv]
                        source = stored[name]
                        for i, (start, count) in enumerate(zip(first, counts[ids], strict=True)):
                            np.testing.assert_array_equal(values[i, :count], source[start : start + count])
                for offset in (0.0, 0.75):
                    p._acceleration.copy_(prior + offset)
                    g, c = p._objective()
                    gc = g.cpu().numpy()
                    cc = c.cpu().numpy()
                    assert np.isfinite(gc).all() and np.isfinite(cc).all()
                    a = unroll(d.qacc).astype(float)
                    M = unroll(d.M).astype(float)
                    F = unroll(d.qfrc_smooth).astype(float)
                    J = unroll(d.efc.J)
                    D = unroll(d.efc.D)
                    r = unroll(d.efc.aref)
                    fr = unroll(d.efc.frictionloss)
                    if p.mjw_model.is_sparse:
                        J = J[:, 0, : w.indices.shape[2] * p.mj_model.nv].reshape(len(seq), -1, p.mj_model.nv)
                    nefc, ne, nf = map(unroll, (d.nefc, d.ne, d.nf))
                    for i in range(len(seq)):
                        m = p.mj_model
                        mass = np.zeros((m.nv, m.nv))
                        mj.mju_sym2dense(mass, M[i], m.M_rownnz, m.M_rowadr, m.M_colind)
                        n = int(nefc[i])
                        e = int(ne[i])
                        f = e + int(nf[i])
                        jac = J[i, :n, : m.nv].astype(float)
                        vel = jac @ a[i] - r[i, :n]
                        z = vel.copy()
                        z[f:] = np.minimum(0, z[f:])
                        bound = fr[i, e:f] / D[i, e:f]
                        z[e:f] = np.clip(z[e:f], -bound, bound)
                        refg = mass @ a[i] - F[i] + jac.T @ (D[i, :n] * z)
                        refc = 0.5 * a[i] @ mass @ a[i] - a[i] @ F[i] + (D[i, :n] * z) @ (vel - 0.5 * z)
                        errg = np.linalg.norm(gc[i] - refg, np.inf) / max(
                            1,
                            np.linalg.norm(refg, np.inf),
                            np.linalg.norm(F[i], np.inf),
                            np.linalg.norm(mass @ a[i], np.inf),
                        )
                        errc = abs(cc[i] - refc) / max(1, abs(refc))
                        maxdiff = np.maximum(maxdiff, [errg, errc])
                assert np.all(maxdiff < 2.0e-4), (key, maxdiff)
                direction, logs = p.optimizer(g)
                assert torch.isfinite(direction).all() and torch.isfinite(logs).all()
            print(
                "PARITY",
                key,
                *maxdiff,
                "peak",
                round(torch.cuda.max_memory_allocated() / 1e6),
                flush=True,
            )


if __name__ == "__main__":
    main()
