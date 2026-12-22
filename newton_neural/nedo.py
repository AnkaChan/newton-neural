# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""NeDO, the Neural Dynamics Optimizer: an implicit Newton solver whose iteration is a trained optimizer.

Use ``SolverNeDO`` to step rigid bodies, cloth and soft bodies. It shares the step interface and solver options
of ``newton.solvers.SolverVBD``. Each iteration evaluates forces once. ``NeDORigidMaximal`` uses them to update
bodies and ``NeDODeformable`` updates particles. Both optimizers use ``NeDONetwork`` and load the packaged weights
unless you pass a checkpoint. Derive from ``NeuralDynamicsOptimizer`` to supply your own optimizer.

``NeDORigidMaximal`` is experimental. Its behavior and performance may change.

.. experimental::
"""

from ._src.nedo.deformable import NeDODeformable
from ._src.nedo.network import NeDONetwork
from ._src.nedo.optimizer import NeuralDynamicsOptimizer
from ._src.nedo.rigid import NeDORigidMaximal
from ._src.solvers.solver_nedo import SolverNeDO

__all__ = ["NeDODeformable", "NeDONetwork", "NeDORigidMaximal", "NeuralDynamicsOptimizer", "SolverNeDO"]
