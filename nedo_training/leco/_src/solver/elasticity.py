"""Membrane and dihedral energies with FP32 or FP64 first derivatives."""

from typing import Any

import warp as wp


@wp.func
def stretching(a: Any, b: Any, dm00: Any, dm10: Any, dm01: Any, dm11: Any,
               area: Any, mu: Any, bulk: Any, stress: Any, slope: Any,
               compute_values: bool, compute_gradients: bool):
    f0, f1 = a * dm00 + b * dm10, a * dm01 + b * dm11
    cross = wp.cross(f0, f1)
    determinant = wp.dot(cross, cross)
    ratio = wp.sqrt(wp.max(determinant, type(mu)(1e-20)))
    value = type(mu)(0.0)
    g1, g2 = type(a)(type(mu)(0.0)), type(a)(type(mu)(0.0))
    if compute_values:
        invariant = wp.dot(f0, f0) + wp.dot(f1, f1)
        density = (type(mu)(.5) * mu * (invariant - type(mu)(2.0) * ratio)
                   + type(mu)(.5) * bulk * (ratio - type(mu)(1.0)) * (ratio - type(mu)(1.0))
                   + stress * (ratio - type(mu)(1.0)))
        if determinant < type(mu)(1e-20):
            density += slope * (determinant - type(mu)(1e-20))
        value = area * density
    if compute_gradients:
        derivative = (bulk * (ratio - type(mu)(1.0)) - mu + stress) / (type(mu)(2.0) * ratio)
        if determinant < type(mu)(1e-20):
            derivative = slope
        p0 = area * (mu * f0 + type(mu)(2.0) * derivative * wp.cross(f1, cross))
        p1 = area * (mu * f1 + type(mu)(2.0) * derivative * wp.cross(cross, f0))
        g1, g2 = p0 * dm00 + p1 * dm01, p0 * dm10 + p1 * dm11
    return value, g1, g2


@wp.func
def stretching_damping(a: Any, b: Any, da: Any, db: Any, dm00: Any, dm10: Any, dm01: Any, dm11: Any,
                       weight: Any, compute_values: bool, compute_gradients: bool):
    """Damping of the Newton VBD membrane on the change of the metric C = F^T F in one step.

    a, b are the two triangle edges now; da, db are their changes from the start of the step. The energy is
    0.5 * weight * |C - C_start|^2 (Frobenius norm), with weight = rest area * tri_kd / timestep. Its
    gradient is the VBD damping force: rest area * tri_kd * (rate of C) : dC/dx. A rigid motion of the
    triangle does not change C, so it gives no damping.
    """
    f0, f1 = a * dm00 + b * dm10, a * dm01 + b * dm11
    d0, d1 = da * dm00 + db * dm10, da * dm01 + db * dm11
    # C - C_start from the change of F: it keeps the precision of a small change in FP32.
    s0, s1 = f0 + f0 - d0, f1 + f1 - d1
    c00, c11 = wp.dot(d0, s0), wp.dot(d1, s1)
    c01 = type(weight)(.5) * (wp.dot(d0, s1) + wp.dot(s0, d1))
    value = type(weight)(0.0)
    g1, g2 = type(a)(type(weight)(0.0)), type(a)(type(weight)(0.0))
    if compute_values:
        value = type(weight)(.5) * weight * (c00 * c00 + type(weight)(2.0) * c01 * c01 + c11 * c11)
    if compute_gradients:
        p0 = type(weight)(2.0) * weight * (c00 * f0 + c01 * f1)
        p1 = type(weight)(2.0) * weight * (c01 * f0 + c11 * f1)
        g1, g2 = p0 * dm00 + p1 * dm01, p0 * dm10 + p1 * dm11
    return value, g1, g2


@wp.func
def normal_derivative(normal: Any, length: Any, gradient: Any):
    return (gradient - normal * wp.dot(normal, gradient)) / length


@wp.func
def hinge_angle(x0: Any, x1: Any, x2: Any, x3: Any, minimum: Any):
    """Dihedral angle as in bending(), and False where bending() gives no energy (a collapsed hinge)."""
    first, second, edge = wp.cross(x2 - x0, x3 - x0), wp.cross(x3 - x1, x2 - x1), x3 - x2
    al, bl, el = wp.length(first), wp.length(second), wp.length(edge)
    if al >= minimum and bl >= minimum and el >= minimum:
        n1, n2 = first / al, second / bl
        return True, wp.atan2(wp.dot(edge / el, wp.cross(n1, n2)), wp.dot(n1, n2))
    return False, minimum - minimum


@wp.func
def bending(x0: Any, x1: Any, x2: Any, x3: Any, weight: Any, offset: Any,
            compute_values: bool, compute_gradients: bool):
    """0.5 * weight * (angle - offset)^2. The elastic energy has offset 0. The VBD bending damping has the
    angle at the start of the step as offset, and weight = rest edge length * edge_kd / timestep."""
    a, b, c, d = x2 - x0, x3 - x0, x3 - x1, x2 - x1
    first, second, edge = wp.cross(a, b), wp.cross(c, d), x3 - x2
    al, bl, el = wp.length(first), wp.length(second), wp.length(edge)
    value = type(weight)(0.0)
    zero = type(x0)(type(weight)(0.0))
    gi, gj, gk, gl = zero, zero, zero, zero
    if al >= type(weight)(1e-6) and bl >= type(weight)(1e-6) and el >= type(weight)(1e-6):
        n1, n2, tangent = first / al, second / bl, edge / el
        cross = wp.cross(n1, n2)
        cosine, sine = wp.dot(n1, n2), wp.dot(tangent, cross)
        angle = wp.atan2(sine, cosine) - offset
        # The shorter way round, for an offset that is not zero.
        if angle > type(weight)(3.141592653589793):
            angle -= type(weight)(6.283185307179586)
        elif angle < type(weight)(-3.141592653589793):
            angle += type(weight)(6.283185307179586)
        if compute_values:
            value = type(weight)(.5) * weight * angle * angle
        if compute_gradients:
            scale = weight * angle / (cosine * cosine + sine * sine)
            dc, ds = -sine * scale, cosine * scale
            g1 = normal_derivative(n1, al, dc * n2 + ds * wp.cross(n2, tangent))
            g2 = normal_derivative(n2, bl, dc * n1 + ds * wp.cross(tangent, n1))
            ge = normal_derivative(tangent, el, ds * cross)
            ga, gb, gc, gd = wp.cross(b, g1), wp.cross(g1, a), wp.cross(d, g2), wp.cross(g2, c)
            gi, gj, gk, gl = -ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge
    return value, gi, gj, gk, gl
