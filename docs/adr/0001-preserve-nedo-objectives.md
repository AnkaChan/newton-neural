# Preserve the objectives of the trained NeDO optimizers

The maximal rigid and deformable networks use position updates, while the generalized reduced network uses an acceleration solve.
A single position objective would change the inputs and updates seen by the reduced network and could require retraining.
Keep each objective and checkpoint intact, and adapt their inputs and outputs inside one SolverNeDO.
