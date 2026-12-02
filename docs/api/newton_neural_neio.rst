.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

newton_neural.neio
==================

NeIO, the Neural Intrinsic Optimizer: an implicit Newton solver whose iteration is a trained optimizer.

Reach for this module to step rigid bodies, cloth and soft bodies with ``SolverNeIO``, a solver with the step and
the keywords of ``newton.solvers.SolverVBD``. It evaluates the forces of the implicit time step once per iteration
and lets two trained optimizers turn them into updates: ``NeIORigid`` for the bodies and ``NeIODeformable`` for the
particles. Both load the weights that come with the package unless they are given a checkpoint.
``NeuralIntrinsicOptimizer`` is the base class to derive an own optimizer from, and ``NeIONetwork`` is the network
of the two trained ones.

.. experimental::

.. py:module:: newton_neural.neio
.. currentmodule:: newton_neural.neio

.. rubric:: Classes

.. autosummary::
   :toctree: _generated
   :nosignatures:

   NeIODeformable
   NeIONetwork
   NeIORigid
   NeuralIntrinsicOptimizer
   SolverNeIO
