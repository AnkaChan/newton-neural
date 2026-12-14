# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cross-check a frozen MJWarp solve with an independent FP64 calculation. Never train on its reference solution."""

import argparse
import json

import numpy as np


def evaluate(data, acceleration):
    """Return absolute cost, gradient, and a Hessian product operator at a fixed active set."""
    M = data["M"][:, data["mass_indices"]].astype(float) * data["mass_mask"]
    smooth = data["smooth"].astype(float)
    J = data["J"].astype(float)
    row = np.arange(J.shape[1])
    active = row < data["nefc"][:, None]
    equality = row < data["ne"][:, None]
    dry = (row < (data["ne"] + data["nf"])[:, None]) & ~equality
    J = np.where(active[:, :, None], J, 0.0)
    D = np.where(active, data["D"], 0.0).astype(float)
    cap = np.where(dry, data["frictionloss"], 0.0).astype(float)
    r = np.einsum("wij,wj->wi", J, acceleration) - np.where(active, data["aref"], 0.0)
    dr = D * r
    slope = np.where(equality, dr, np.where(dry, np.clip(dr, -cap, cap), np.minimum(dr, 0.0)))
    quadratic = equality | np.where(dry, np.abs(dr) < cap, r < 0.0)
    phi = np.where(quadratic, 0.5 * dr * r, np.where(dry, cap * (np.abs(r) - 0.5 * cap / np.where(dry, D, 1.0)), 0.0))
    ma = np.einsum("wij,wj->wi", M, acceleration)
    cost = ((0.5 * ma - smooth) * acceleration).sum(1) + phi.sum(1)
    g = ma - smooth + np.einsum("wij,wi->wj", J, slope)

    def hv(p):
        jp = np.einsum("wij,wj->wi", J, p)
        return np.einsum("wij,wj->wi", M, p) + np.einsum("wij,wi->wj", J, D * quadratic * jp)

    return cost, g, hv


def audit(data):
    a = data["reference_qacc"].astype(float)
    value, g, _ = evaluate(data, a)
    np.testing.assert_allclose(value, data["reference_cost"], rtol=1e-8, atol=1e-7)

    # Judge cancellation in near-stationary gradients relative to the force terms.
    def norms(x):
        return np.linalg.norm(x, axis=-1)

    M = data["M"][:, data["mass_indices"]].astype(float) * data["mass_mask"]
    np.testing.assert_array_equal(M, M.transpose(0, 2, 1))
    np.linalg.cholesky(M)
    error = norms(g - data["reference_g"]) / np.maximum(1, norms(data["smooth"]) + norms((M @ a[..., None])[..., 0]))
    rng = np.random.default_rng(42)
    a = a + 5 * rng.normal(size=a.shape)
    p = rng.normal(size=a.shape)
    p = p / norms(p)[:, None]
    _, g, hv = evaluate(data, a)
    h = 1e-4
    cp, gp, _ = evaluate(data, a + h * p)
    cm, gm, _ = evaluate(data, a - h * p)
    slope = (g * p).sum(-1)
    fd = np.abs((cp - cm) / (2 * h) - slope) / np.maximum(1, np.abs(slope))
    he = norms((gp - gm) / (2 * h) - hv(p)) / np.maximum(1, norms(hv(p)))
    stats = {
        name: {"median": float(np.median(x)), "max": float(np.max(x))}
        for name, x in [("native_gradient_scaled", error), ("directional_error", fd), ("hessian_product_error", he)]
    }
    print(json.dumps(dict(worlds=len(a), nv=a.shape[1], max_rows=int(data["nefc"].max()), **stats), indent=2))
    for x in (error, fd, he):
        np.testing.assert_array_less(x, 1e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot")
    args = parser.parse_args()
    with np.load(args.snapshot, allow_pickle=False) as archive:
        audit(dict(archive))
