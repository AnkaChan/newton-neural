.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

newton_neural.nedo
==================

NeDO, the Neural Dynamics Optimizer: an implicit Newton solver whose iteration is a trained optimizer.

Use ``SolverNeDO`` to step rigid bodies, cloth and soft bodies. It shares the step interface and solver options
of ``newton.solvers.SolverVBD``. Each iteration evaluates forces once. ``NeDORigidMaximal`` uses them to update
bodies and ``NeDODeformable`` updates particles. Both optimizers use ``NeDONetwork`` and load the packaged weights
unless you pass a checkpoint. Derive from ``NeuralDynamicsOptimizer`` to supply your own optimizer.

``NeDORigidMaximal`` is experimental. Its behavior and performance may change.

.. experimental::

.. py:module:: newton_neural.nedo
.. currentmodule:: newton_neural.nedo

.. rubric:: Classes

.. autosummary::
   :toctree: _generated
   :nosignatures:

   NeDODeformable
   NeDONetwork
   NeDORigidMaximal
   NeuralDynamicsOptimizer
   SolverNeDO
