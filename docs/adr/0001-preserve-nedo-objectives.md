# Match each optimizer to its trained objective

## Decision

Use the packaged weights without retraining or conversion. The solver supplies
world forces and torques, then accepts proposals in physical units. Each optimizer
owns its feature construction, scaling and history representation.

## Reason

Rigid history records directions in a body frame. Particle history records
displacements in world coordinates. A truncated update changes the quantity
each network needs for its next prediction.

## Consequences

Each optimizer implements `iterate` and `commit`. They share inference,
buffer management and history storage code. Verify the second iteration after
a truncated update to check the [frame and scale conversions](../../notes/nedo-rebuild/force-optimizer.md#25-data-structures).
