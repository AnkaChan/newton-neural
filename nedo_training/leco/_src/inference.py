import json
from dataclasses import replace
from pathlib import Path

import torch

from .config import resolve_device
from .data.io import load_sequence, read_checkpoint, save_rollout
from .data.sequence import sequence_paths
from .nn.network import LearnedOptimizer
from .sim.builder import ModelBuilder
from .sim.control import Control
from .sim.state import State
from .solver.solver_learned import SolverLearned


def inference_solver_config(solver, *, self_contact_dat=True):
    """Do not inherit a training-only opt-out when replaying a checkpoint."""
    if not self_contact_dat:
        return replace(solver, dat=False, reuse_collision_snapshot=False, truncated_scale=False,
                       collision_detection="pre_post_init" if solver.collision_detection == "dynamic"
                       else solver.collision_detection)
    if solver.dat:
        return solver
    return replace(solver, dat=True, dat_mode="incremental", collision_detection="dynamic")


def infer(config, checkpoint_path, sequence_name, output, *, start_frame=0, steps=None, self_contact_dat=True,
          predictor_attempts=None):
    settings = inference_solver_config(config.solver, self_contact_dat=self_contact_dat)
    contact = {"self_contact_dat": settings.dat, "dat_mode": settings.dat_mode if settings.dat else None,
               "collision_detection": settings.collision_detection}
    device = resolve_device()
    checkpoint = read_checkpoint(checkpoint_path)
    network = LearnedOptimizer(**checkpoint["config"]["network"]).to(device).eval()
    network.load_state_dict(checkpoint["network"])
    network.compile(dynamic=False)
    data = config.data
    path = Path(sequence_name)
    if not path.is_file():
        paths = sequence_paths(data.vto_root, data.cloth_transformer_root, seed=config.seed, split=data.split)
        matches = [p for p in paths if p.name == sequence_name or p.stem == sequence_name]
        if len(matches) != 1:
            raise ValueError(f"sequence must identify one dataset file; found {len(matches)} matches")
        path = matches[0]
    sequence = load_sequence(path, smpl_model=data.smpl_model, start_frame=start_frame,
                             steps=steps, dt=config.physics.timestep)
    model = ModelBuilder(sequence.rest.to(device), sequence.faces.to(device),
                         pinned=sequence.pin_mask.to(device)).build(config.material, config.physics)
    solver = SolverLearned(model, network, sequence.body_faces.to(device), config=settings,
                           predictor_attempts=predictor_attempts)
    contact["predictor_attempts"] = solver.predictor_attempts
    print(json.dumps({"event": "inference", **contact}), flush=True)  # noqa: T201
    state = State(sequence.initial_positions.to(device), sequence.initial_velocity.to(device))
    positions, bodies, energy = [state.positions.cpu()], [sequence.body_at(0)], []
    complete = False
    try:
        for frame in range(sequence.num_steps):
            pins = sequence.pins_at(frame + 1)
            control = Control(sequence.body_at(frame).to(device), sequence.body_at(frame + 1).to(device),
                               None if pins is None else pins.to(device))
            scale = checkpoint["contact_scale"]
            terms = solver.step(state, control,
                                body_stiffness=config.physics.body_contact_stiffness * scale,
                                cloth_stiffness=config.physics.cloth_contact_stiffness * scale)
            positions.append(state.positions.cpu())
            bodies.append(control.body_next.cpu())
            energy.append(terms)
            if frame == 0 or (frame + 1) % 100 == 0 or frame + 1 == sequence.num_steps:
                print(json.dumps(dict(step=frame + 1, steps=sequence.num_steps, energy=sum(terms.values()))), flush=True)
        complete = True
    finally:
        save_rollout(output, torch.stack(positions), sequence.faces, sequence.dt,
                     body_positions=torch.stack(bodies), body_faces=sequence.body_faces,
                     metadata={**sequence.metadata, **contact, "source": sequence.source,
                               "checkpoint": str(Path(checkpoint_path).resolve()), "complete": complete},
                     energy=energy)
    return Path(output)
