# NeDO

NeDO advances a scene that can contain rigid bodies, articulated mechanisms and deformable objects.

## Language

**NeDO solver**:
The single owner of a physical time step for the scene.
_Avoid_: Rigid solver, reduced solver, deformable solver when referring to parts of NeDO

**Neural dynamics optimizer**:
A learned rule that proposes a change to the current estimate during a solver iteration.
_Avoid_: Solver, integrator

**Joint coordinate choice**:
The choice of maximal or reduced coordinates for an individual joint within a mechanism.
_Avoid_: Articulation mode
