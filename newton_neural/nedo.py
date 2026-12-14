# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""NeDO, the Neural Dynamics Optimizer: an implicit Newton solver whose iteration is a trained optimizer.

Reach for this module to step rigid bodies, cloth and soft bodies with ``SolverNeDO``, a solver with the step and
the keywords of ``newton.solvers.SolverVBD``. It evaluates the forces of the implicit time step once per iteration
and lets two trained optimizers turn them into updates: ``NeDORigid`` for the bodies and ``NeDODeformable`` for the
particles. Both load the weights that come with the package unless they are given a checkpoint.
``NeuralDynamicsOptimizer`` is the base class to derive an own optimizer from, and ``NeDONetwork`` is the network
of the two trained ones.

``NeDORigid`` is an experiment: it may change drastically at any time, and its performance is not guaranteed.

For generalized accelerations use SolverNeDOReduced with NeDOReduced. Build one NeuralReducedOptimizer per
moving tree in MuJoCo order. NeDOFranka, NeDOFreeBody and NeDOHinge implement the pilot embodiments. Their
direction heads require trained weights. The MJWarp solver keeps all native constraint rows coupled.
The maximal and deformable optimizers retain the VBD step in SolverNeDO.

.. experimental::
"""

from ._src.nedo.deformable import NeDODeformable
from ._src.nedo.network import NeDONetwork
from ._src.nedo.optimizer import NeuralDynamicsOptimizer
from ._src.nedo.reduced import NeDOFranka, NeDOFreeBody, NeDOHinge, NeDOReduced, NeuralReducedOptimizer
from ._src.nedo.rigid import NeDORigid
from ._src.solvers.solver_nedo import SolverNeDO
from ._src.solvers.solver_nedo_reduced import SolverNeDOReduced

__all__ = [
    "NeDODeformable",
    "NeDOFranka",
    "NeDOFreeBody",
    "NeDOHinge",
    "NeDONetwork",
    "NeDOReduced",
    "NeDORigid",
    "NeuralDynamicsOptimizer",
    "NeuralReducedOptimizer",
    "SolverNeDO",
    "SolverNeDOReduced",
]
