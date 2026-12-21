# A body shared by maximal and reduced joints

> **Paused design.** The current scope selects one rigid mode per SolverNeDO instance and delegates coupling to Newton. See the [decision log](../decisions.md). The mixed-joint design below is retained for reference.

Round 2 Q3 chose a moving base with returned reactions. Anka confirmed the incoming tree joint rule for bodies with multiple incident joints (2026-12-21, chat).
The original Newton articulation and body IDs stay intact. The solver builds a separate map of independent coordinates.

## One pose, several sources of load

Newton identifies parent and child endpoints (`sim/model.py:1491-1500`).
Its articulation builder rejects distinct tree parents for one child (`sim/builder.py:4471-4482`).
The regular tree range excludes converted loop closures (`sim/model.py:1634-1641`).
Resolve the pose of a dynamic body B from its incoming tree edge. Outgoing edges never grant another pose update.

| B's incoming tree edge | Independent variables | What happens to a maximal joint attached to B? |
| --- | --- | --- |
| Maximal or absent | One six-component body increment for B | Its endpoint wrench contributes to B's body residual. |
| Reduced | The coordinates along the reduced path and the motion of its base | Its endpoint wrench loads the reduced dynamics. B has no independent body increment. |
| Prescribed B | The caller supplies motion | A reaction can be reported. Neither optimizer moves B. |

A closure supplies endpoint loads only. Reject a reduced cycle or two reduced pose definitions for one body.
Several outgoing joints are ordinary branches. Several axes of one joint share one coordinate choice.

## B as a moving base

```
P
└── maximal j0 ── B
                  ├── reduced j1 ── C
                  ├── reduced j2 ── D
                  └── maximal j3 ── E
```

With single-axis hinges at j1 and j2, the B, C, D part has eight independent tangent components.
B contributes six. C and D contribute one each. E has its own body increment.
Read the same trial pose, twist and acceleration of B in both reduced branches.
Use the joint frames and center-of-mass velocity convention in `sim/articulation.py:366-399`.
At the current iterate, sum world-frame wrenches about the center of mass of B.

```
body residual of B = own inertial and external terms
                   + direct contacts on B
                   + j0 wrench on B + j3 wrench on B
                   + reaction from branch C + reaction from branch D
```

Shift each wrench from point p to B's center c using `moment_at_c = moment_at_p + (p - c) cross force`.
Preserve the equal and opposite load on the other endpoint of each maximal joint.
For a branch below B, calculate its support load by inverse dynamics and negate it to get the reaction on B.
Include the branch inertia, gravity, applied loads, contacts and joint actuation consistently.
Exclude B's own mass from the branch. A load on C enters the branch once. Do not also scatter it directly to B.
Sum reactions only from the first reduced edges leaving B. Descendants are already included in those reactions.

One way to check the moving-base terms is to partition a branch's equations at B.
Let b denote base motion expressed at B's center of mass and r the branch joint coordinates.
Let h include the velocity bias, and f include all applied generalized loads except the unknown support at B.
Use consistent frames and acceleration conventions. Here M contains only branch mass.

```
reduced residual = M_rr a_r + M_rb a_b + h_r - f_r
reaction on B    = f_b - h_b - M_bb a_b - M_br a_r
```

These equations define a check for the wrapper. The generalized optimizer still receives its native acceleration residual.
There is no learned free-base increment for B. A single block evaluation need not satisfy the coupled equations.
The exchange schedule and the map from a trial maximal pose to base acceleration need validation.

## B inside the reduced tree

Change j0 to reduced and leave j3 maximal. Reconstruct B by forward kinematics from P and j0.
Evaluate j3 at the current B and E poses. Apply its wrench to B as an external load and the opposite load to E.
For a wrench W about B's center, the generalized load is `J_Bᵀ W`, with the twist Jacobian taken at that center.
At a hinge with world axis u through o, the scalar load is `u dot (moment_at_c + (c - o) cross force)`.
A fixed reduced joint has no scalar slot and still transfers the wrench.
Continue the reaction calculation to the first independent moving base or to the world.
Use either a reverse wrench traversal or the corresponding Jacobian product for a given load, never both.
The native mass and bias terms already include the reduced descendants.

## Checks before accepting this design

- Hold B still, disable gravity and drives, and leave the two reduced hinges free at rest. Both branch reactions should vanish.
- Use two fixed reduced children of masses 2 kg and 3 kg. With gravity off and a base acceleration of 4 m/s² along x, expect a combined reaction of -20 N along x. B's own mass must not affect that result.
- Move the two branches to opposite sides of B. Equal forces can cancel moments while adding in translation.
- Switch j0 to reduced. Verify that j3 still produces a generalized load but the independent B pose row disappears.
- Compare a closed chain against a reference with one explicit closure. Count one evaluation per maximal edge and one inertia contribution per body.
