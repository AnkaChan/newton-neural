"""Stable Neo-Hookean tetrahedra: two more rows of the physical objective, as Newton's VBD tets.

The rows follow the rows of energy.TERM_NAMES. Energy and BatchedEnergy launch these kernels after the
fused kernel, so the tet terms take the same training path as every other term.
"""

import warp as wp

# Keep the first-derivative arithmetic in float32 without implicit contraction.
wp.set_module_options({"enable_backward": False, "fuse_fp": False})

TET_TERM_NAMES = ("tet_elasticity", "tet_damping")


@wp.func
def tet_terms(
    t: int,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    tets: wp.array2d[wp.int64], dm_inverse: wp.array[wp.mat33], materials: wp.array2d[float], dt: float,
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
):
    """Elasticity psi = mu/2 (|F|^2 - 3) + lam/2 ((J - alpha)^2 - (1 - alpha)^2), alpha = 1 + mu/lam.

    Smith et al. 2018 without the logarithm, zero at rest and finite for inverted tets. The kernel
    coefficients come from the Lame pair as in Newton (evaluate_volumetric_neo_hookean_force_and_hessian):
    mu = k_mu, lam = k_lambda + k_mu. The damping row is rest volume * k_damp / (2 dt) * |C - C_start|^2 with
    C = F^T F; minus its gradient is Newton's damping force. An output with no rows is not computed.
    """
    mu, damping = materials[t, 0], materials[t, 2]
    lam = materials[t, 1] + mu
    if not (mu > 0.0 or materials[t, 1] > 0.0):
        return
    i, j, k, l = tets[t, 0], tets[t, 1], tets[t, 2], tets[t, 3]
    inverse = dm_inverse[t]
    volume = 1.0 / (wp.determinant(inverse) * 6.0)
    f = wp.matrix_from_cols(x[j] - x[i], x[k] - x[i], x[l] - x[i]) * inverse
    alpha = 1.0 + mu / (wp.sign(lam) * wp.max(wp.abs(lam), 1.0e-6))
    stretch = wp.determinant(f) - alpha
    if values.shape[0] > 0:
        values[0, t] = volume * (0.5 * mu * (wp.ddot(f, f) - 3.0)
                                 + 0.5 * lam * (stretch * stretch - (1.0 - alpha) * (1.0 - alpha)))
    if gradients.shape[0] > 0:
        f0, f1, f2 = wp.vec3(f[0, 0], f[1, 0], f[2, 0]), wp.vec3(f[0, 1], f[1, 1], f[2, 1]), wp.vec3(f[0, 2], f[1, 2], f[2, 2])
        # Columns of the cofactor matrix, dJ/dF.
        cofactor = wp.matrix_from_cols(wp.cross(f1, f2), wp.cross(f2, f0), wp.cross(f0, f1))
        h = volume * (mu * f + lam * stretch * cofactor) * wp.transpose(inverse)
        gj, gk, gl = wp.vec3(h[0, 0], h[1, 0], h[2, 0]), wp.vec3(h[0, 1], h[1, 1], h[2, 1]), wp.vec3(h[0, 2], h[1, 2], h[2, 2])
        wp.atomic_add(gradients, 0, i, -gj - gk - gl)
        wp.atomic_add(gradients, 0, j, gj)
        wp.atomic_add(gradients, 0, k, gk)
        wp.atomic_add(gradients, 0, l, gl)
    if damping > 0.0:
        # C - C_start from the change of F in this step: it keeps the precision of a small change in FP32.
        moved = x[i] - current[i]
        d = wp.matrix_from_cols(x[j] - current[j] - moved, x[k] - current[k] - moved, x[l] - current[l] - moved) * inverse
        s = f + f - d
        c = 0.5 * (wp.transpose(d) * s + wp.transpose(s) * d)
        weight = volume * damping / dt
        if values.shape[0] > 0:
            values[1, t] = 0.5 * weight * wp.ddot(c, c)
        if gradients.shape[0] > 0:
            h = 2.0 * weight * f * c * wp.transpose(inverse)
            gj, gk, gl = wp.vec3(h[0, 0], h[1, 0], h[2, 0]), wp.vec3(h[0, 1], h[1, 1], h[2, 1]), wp.vec3(h[0, 2], h[1, 2], h[2, 2])
            wp.atomic_add(gradients, 1, i, -gj - gk - gl)
            wp.atomic_add(gradients, 1, j, gj)
            wp.atomic_add(gradients, 1, k, gk)
            wp.atomic_add(gradients, 1, l, gl)


@wp.kernel
def tet_energy(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    tets: wp.array2d[wp.int64], dm_inverse: wp.array[wp.mat33], materials: wp.array2d[float], dt: float,
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
):
    tet_terms(wp.tid(), x, current, tets, dm_inverse, materials, dt, values, gradients)


@wp.struct
class TetTrajectory:
    dt: float
    x: wp.array[wp.vec3]
    current: wp.array[wp.vec3]
    tets: wp.array2d[wp.int64]
    dm_inverse: wp.array[wp.mat33]
    materials: wp.array2d[float]
    values: wp.array2d[float]
    gradients: wp.array2d[wp.vec3]


@wp.kernel
def tet_energy_batch(trajectories: wp.array[TetTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.tets.shape[0]:
        tet_terms(index, t.x, t.current, t.tets, t.dm_inverse, t.materials, t.dt, t.values, t.gradients)
