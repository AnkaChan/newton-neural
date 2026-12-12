"""Replay a live update of this trainer on the reference rigid A7 trainer, from one shared state.

The reference is the `training_runtime` of neio-rigid-training-speed, the trainer that this directory was ported
from. Its package is named `leco`, so both trainers load into one process. A replay copies the weights, the slots
of the weight optimizers, the poses, the histories, the model tensors and the frozen contacts of every pool, runs
one update in each trainer and compares what the update computes: the force and torque before the proposal, the
objective before and after it, the proposed poses and step scales, the gradient of every weight and the change of
every weight after Muon and AdamW.
"""
import copy
from dataclasses import fields
import sys

import torch

from nedo_rigid.energy import body_gradient
import multigpu

GROUPS = ("force", "torque", "before", "loss", "x", "q", "log_scale", "grad", "delta")


def reference_modules(root):
    """The modules of the reference trainer at `root`."""
    if str(root) not in sys.path:
        sys.path.append(str(root))
    from leco._src.nn import features, network
    from leco._src.rigid import contact, energy, model, solver
    from leco._src.sim import state
    from leco._src.training import runner
    return dict(features=features, network=network, contact=contact, energy=energy, model=model, solver=solver,
                state=state, runner=runner)


def reference_sim(ref, sim, network):
    """The reference trainer's world batch in the state of `sim`, with the reference network `network`."""
    model = sim.model
    values = {item.name: getattr(model, item.name) for item in fields(model) if item.name != "pairs"}
    loops = torch.arange(model.bodies, device=model.world.device)
    parent, child = model.pairs.unbind(1)
    edges = torch.stack((torch.cat((parent, child, loops)), torch.cat((child, parent, loops))))
    values["graph"] = ref["features"].MeshGraph.build(edges, model.bodies)
    other = ref["solver"].RigidSim(ref["model"].RigidModel(**values), network)
    for name in ("x", "q", "v", "w", "time", "iteration", "budget", "frozen", "contact_scale", "last_acceleration",
                 "has_acceleration", "dof_value", "candidate"):
        setattr(other, name, getattr(sim, name))
    history = sim.history
    other.history = ref["state"].History(history.last_gradient, history.last_update, history.log_scale[:, None],
                                         history.older)
    context = dict(vars(sim.context))
    if context["contacts"] is not None:
        context["contacts"] = ref["energy"].Contacts(**vars(context["contacts"]))
    other.context = ref["energy"].StepContext(**context)
    return other


def finish(data, net, optimizers, worlds):
    """Reduce the gradients as the trainer does, take the optimizer steps and record gradients and weight changes."""
    assert multigpu.synchronize(net, True, worlds)
    for name, parameter in net.named_parameters():
        data["grad/" + name] = parameter.grad.clone()
    before = [parameter.detach().clone() for parameter in net.parameters()]
    for optimizer in optimizers.values():
        optimizer.step()
    for (name, parameter), previous in zip(net.named_parameters(), before, strict=True):
        data["delta/" + name] = parameter.detach() - previous


def record(data, name, force, initial, after, sim, log_scale):
    data.update({name + "/" + key: tensor.detach().clone() for key, tensor in
                 [("force", force[:, :3]), ("torque", force[:, 3:]), ("before", initial), ("loss", after),
                  ("x", sim.pending[0]), ("q", sim.pending[1]), ("log_scale", log_scale)]})


def evaluate(state):
    """One update of this trainer on copies of the weights and of the optimizer slots."""
    learned, optimizers = copy.deepcopy((state["learned"], state["optimizers"]))
    learned.zero_grad(set_to_none=True)
    data, counts = {}, {}
    for name, pool in state["pools"].items():
        sim = copy.copy(pool.sim)
        sim.network = learned
        force, initial = body_gradient(sim.model, *sim.candidate, sim.context, sim.objective)
        after, valid = sim.iterate()
        assert bool(valid.all()), name
        after.sum().backward()
        record(data, name, force, initial, after, sim, sim.pending[2].log_scale)
        counts[name] = dict(contacts=len(sim.context.contacts.world), joints=len(sim.model.joint_child),
                            resets=pool.resets, rods=0 if sim.model.rod_joint is None else len(sim.model.rod_joint))
    finish(data, learned.network, optimizers, state["global_worlds"])
    return data, counts


def evaluate_reference(state, ref):
    """The same update in the reference trainer: its eager energy, its network and its optimizers."""
    learned = state["learned"]
    net = ref["network"].LearnedOptimizer(**learned.training_config).cuda().train()
    net.load_state_dict(learned.network.state_dict())
    rate = next(iter(state["optimizers"].values())).param_groups[0]["lr"]
    schedule = type("Schedule", (), dict(optimizer="muon", weight_decay=1.0e-6, learning_rate_schedule=[
        dict(step=0, rate=rate, interpolation="linear"), dict(step=1, rate=rate, interpolation="linear")]))
    optimizers = ref["runner"].build_optimizers(net, schedule)
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(copy.deepcopy(state["optimizers"][name].state_dict()))
    data = {}
    for name, pool in state["pools"].items():
        sim = reference_sim(ref, pool.sim, net)
        force, initial = ref["energy"].body_gradient(sim.model, *sim.candidate, sim.context)
        after, valid = sim.iterate()
        assert bool(valid.all()), name
        after.sum().backward()
        record(data, name, force, initial, after, sim, sim.pending[2].log_scale[:, 0])
    finish(data, net, optimizers, state["global_worlds"])
    return data


def errors(a, b):
    stats = {}
    for group in GROUPS:
        keys = [k for k in a if k.startswith(group + "/") or k.endswith("/" + group)]
        x, y = [torch.cat([d[k].reshape(-1) for k in keys]).double() for d in (a, b)]
        diff = x - y
        assert torch.isfinite(diff).all()
        stats[group] = dict(max_abs=float(diff.abs().max()), rel_l2=float(diff.norm() / x.norm().clamp_min(1e-30)),
                            reference_max_abs=float(x.abs().max()), elements=x.numel())
    return stats


def check_errors(result):
    """Raise when the integrated update is further from the reference than the gate allows."""
    for group, metrics in result["integrated"].items():
        limit = 1e-5
        if group == "delta":
            # Muon casts its matrix update to bfloat16 inside the optimizer: a rounding that flips moves one
            # element by 1/256 of its size. The reference shows this noise against its own repeat.
            limit = max(.005, 3 * result["reference_repeat"]["delta"]["rel_l2"])
        if metrics["rel_l2"] > limit:
            raise AssertionError(f"{group}: relative L2 {metrics['rel_l2']} exceeds {limit}")


def compare(state, root):
    ref = reference_modules(root)
    for pool in state["pools"].values():
        collider = pool.collider
        args = (collider.contacts, pool.model.mass.dtype)
        old = ref["contact"].NewtonCollider.unpack(collider, *args)
        new = collider.unpack(*args)
        for key, value in vars(old).items():
            if value is not None:
                torch.testing.assert_close(getattr(new, key), value, rtol=0, atol=0)
    a = evaluate_reference(state, ref)
    repeat = evaluate_reference(state, ref)
    b, counts = evaluate(state)
    return dict(pools=counts, reference_repeat=errors(a, repeat), integrated=errors(a, b))
