# NeDO glossary

**Time step**

One advance of the simulation by a specified duration.

**Iteration**

One round of force evaluation, proposals, position updates and history commits within a time step.

**Maximal coordinates**

A position and orientation for each rigid body. Joints act on the connected bodies through forces and torques.

**Force pass**

Evaluation of the negative gradient of the implicit step at one configuration. It includes inertia, material forces, joints, attachments and contact.

**Neural dynamics optimizer**

A learned rule that uses forces, geometry and history to propose a change to the current estimate.

**Proposal**

A requested change in body pose or particle position.

**Applied update**

The actual change after filtering and truncation.

**Commit**

The operation that records an applied update in optimizer history.
