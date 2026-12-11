from typing import Any

import warp as wp


@wp.func
def contact_potential(distance: Any, radius: Any, stiffness: Any, minimum: Any, cubic: bool):
    """Return energy and normal load; stiffness is in N/m for both laws."""
    if cubic:
        penetration = wp.max(radius - distance, type(distance)(0.0))
        load = stiffness * (penetration / radius) * penetration
        return load * penetration / type(distance)(3.0), load
    tau = radius / type(distance)(2.0)
    scale = stiffness * tau * tau
    value = type(distance)(0.0)
    load = type(distance)(0.0)
    if distance < radius:
        if distance >= tau:
            value = type(distance)(0.5) * stiffness * (radius - distance) * (radius - distance)
            load = stiffness * (radius - distance)
        elif distance > minimum:
            value = type(distance)(0.5) * scale - scale * wp.log(distance / tau)
            load = scale / distance
        else:
            offset = distance - minimum
            value = (type(distance)(0.5) * scale - scale * wp.log(minimum / tau)
                     - scale / minimum * offset + type(distance)(0.5) * scale / (minimum * minimum) * offset * offset)
            load = scale * (type(distance)(2.0) * minimum - distance) / (minimum * minimum)
    return value, load
