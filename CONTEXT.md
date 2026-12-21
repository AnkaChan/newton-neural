# NeDO

The first rebuild advances maximal rigid bodies and deformable particles in one solver.

## Language

**NeDO solver**:
SolverNeDO controls the iteration loop. It evaluates forces once per round and runs each active optimizer once.
_Avoid_: Rigid solver, reduced solver, deformable solver when referring to parts of NeDO

**Neural dynamics optimizer**:
A learned rule that proposes a change to the current estimate during a solver iteration.
_Avoid_: Solver, integrator

**NeDOStateData**:
The solver's per-step view of the inputs to its optimizers. Each solver instance fills only the fields needed for its active calculations.

**Force pass**:
One evaluation of the implicit step at the current positions. The solver includes inertia, material forces, joints, attachments and contact. The resulting world forces and torques are the negative gradients that the optimizers use to build features.

**Applied update**:
The change the solver actually made after any filtering, truncation or rounding. After all active updates have been applied, each optimizer receives its own change through `commit(applied)`.

**Optimizer role**:
The argument `rigid_optimizer` selects the optimizer for body pose updates.
The argument `particle_optimizer` selects the optimizer for particle displacements.

**Objective**:
The physical quantity a solver iteration seeks to minimize. The coordinate choice determines which variables can change, while the objective defines the residual used to propose that change.

## Terms for the deferred reduced design

**Rigid coordinate mode**:
The choice of maximal or reduced coordinates for all rigid dynamics in one solver instance. Active particles advance on every iteration in either mode.

**Generalized reduced optimizer**:
One learned rule for reduced joints across different mechanisms. The same weights can serve multiple mechanisms with separate motion histories.
_Avoid_: Robot-specific optimizer

## Terms from the paused mixed-joint design

**Moving base**:
A body whose motion supplies the boundary condition for one or more reduced branches. Each branch exerts a reaction force and moment on the base.

**Incoming tree joint**:
The joint in the articulation tree for which the body is the child. A root without a parent joint has none.

**Outgoing tree joint**:
A joint in the articulation tree for which the body is the parent. A body can have several.
_Avoid_: Outcoming joint
