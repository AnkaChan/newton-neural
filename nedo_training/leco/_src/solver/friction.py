from typing import Any

import warp as wp


@wp.func
def friction_work(relative: Any, normal: Any, load: Any, epsilon: Any):
    """Value and slip derivative with frozen normal and Coulomb load."""
    tangent = relative - wp.dot(relative, normal) * normal
    distance = wp.length(tangent)
    ratio = wp.min(distance / epsilon, type(load)(1.0))
    value = load * (distance - epsilon / type(load)(3.0))
    derivative = load
    if distance < epsilon:
        value = load * distance * ratio * (type(load)(1.0) - ratio / type(load)(3.0))
        derivative = load * ratio * (type(load)(2.0) - ratio)
    gradient = type(relative)(type(load)(0.0))
    if distance > type(load)(0.0):
        gradient = derivative * (tangent / distance)
        gradient -= wp.dot(gradient, normal) * normal
    return value, gradient
