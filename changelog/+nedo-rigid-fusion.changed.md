``SolverNeDO`` now fuses inference for the fully local rigid model on supported CUDA devices in TF32 and FP16.
Set ``rigid_inference_backend="torch"`` to use PyTorch independently of particle inference.
Use ``rigid_precision`` and ``deformable_precision`` to override the shared ``precision`` setting per network.
