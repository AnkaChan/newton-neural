# NeDO

NeDO advances a scene that can contain rigid bodies, articulated mechanisms and deformable objects.

## Language

**NeDO solver**:
A solver that advances the part of a scene assigned to it using one rigid coordinate mode.
_Avoid_: Rigid solver, reduced solver, deformable solver when referring to parts of NeDO

**Neural dynamics optimizer**:
A learned rule that proposes a change to the current estimate during a solver iteration.
_Avoid_: Solver, integrator

**NeDOStateData**:
The solver's per-step view of the inputs to its optimizers. Each solver instance fills only the fields needed for its active calculations.

**Applied update**:
The change the solver actually made after any filtering, truncation or rounding. The optimizer receives it through `commit(applied)`. For reduced coordinates it is the realized change in generalized acceleration.

**Rigid coordinate mode**:
The choice of maximal or reduced coordinates for all rigid dynamics in one solver instance. Active particles advance on every iteration in either mode.

**Optimizer formulation**:
The `formulation` class attribute tells SolverNeDO which calculation an optimizer supports. A custom optimizer can declare it or inherit it.

**Generalized reduced optimizer**:
One learned rule for reduced joints across different mechanisms. The same weights can serve multiple mechanisms with separate motion histories.
_Avoid_: Robot-specific optimizer

**Objective**:
The physical quantity a solver iteration seeks to minimize. The coordinate choice determines which variables can change, while the objective defines the residual used to propose that change.

## Terms from the paused mixed-joint design

**Moving base**:
A body whose motion supplies the boundary condition for one or more reduced branches. Each branch exerts a reaction force and moment on the base.

**Incoming tree joint**:
The joint in the articulation tree for which the body is the child. A root without a parent joint has none.

**Outgoing tree joint**:
A joint in the articulation tree for which the body is the parent. A body can have several.
_Avoid_: Outcoming joint
