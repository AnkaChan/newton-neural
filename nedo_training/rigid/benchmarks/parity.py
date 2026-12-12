"""Replay a live A7 update on detached copies of the weights and optimizer slots."""
import copy
import importlib.util
import sys
from pathlib import Path

import torch

from leco._src.rigid.energy import body_gradient
import multigpu


def read_reference(root, name):
    path = Path(root) / "leco/_src/rigid" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"leco._src.rigid.reference_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def evaluate(state, reference=None):
    net, optimizers = copy.deepcopy((state["network"], state["optimizers"]))
    net.zero_grad(set_to_none=True)
    data = {}
    counts = {}
    for name, pool in state["pools"].items():
        sim = copy.copy(pool.sim)
        sim.network = net
        if reference is None:
            force, initial = body_gradient(sim.model, *sim.candidate, sim.context, sim.objective)
        else:
            sim.graph_network = False
            sim.objective = reference.energy
            force, initial = reference.body_gradient(sim.model, *sim.candidate, sim.context)
        after, valid = sim.iterate()
        assert bool(valid.all()), name
        after.sum().backward()
        data.update({name + "/" + key: tensor.detach().clone() for key, tensor in
                     [("force", force[:, :3]), ("torque", force[:, 3:]), ("before", initial),
                      ("loss", after), ("x", sim.pending[0]), ("q", sim.pending[1]),
                      ("log_scale", sim.pending[2].log_scale)]})
        counts[name] = dict(contacts=len(sim.context.contacts.world), joints=len(sim.model.joint_child),
                            resets=pool.resets, rods=0 if sim.model.rod_joint is None else len(sim.model.rod_joint))
    assert multigpu.synchronize(net, True, state["global_worlds"])
    for name, p in net.named_parameters():
        data["grad/" + name] = p.grad.clone()
    before = [p.detach().clone() for p in net.parameters()]
    for opt in optimizers.values():
        opt.step()
    for (name, p), previous in zip(net.named_parameters(), before, strict=True):
        data["delta/" + name] = p.detach() - previous
    return data, counts


def errors(a, b):
    stats = {}
    for group in ("force", "torque", "before", "loss", "x", "q", "log_scale", "grad", "delta"):
        keys = [k for k in a if k.startswith(group + "/") or k.endswith("/" + group)]
        x, y = [torch.cat([d[k].reshape(-1) for k in keys]).double() for d in (a, b)]
        diff = x - y
        assert torch.isfinite(diff).all()
        stats[group] = dict(max_abs=float(diff.abs().max()), rel_l2=float(diff.norm() / x.norm().clamp_min(1e-30)),
                            reference_max_abs=float(x.abs().max()), elements=x.numel())
    return stats


def check_errors(stats):
    # Muon casts its matrix update to bfloat16 inside the original optimizer.
    for group, metrics in stats.items():
        limit = .005 if group == "delta" else 1e-5
        if metrics["rel_l2"] > limit:
            raise AssertionError(f"{group}: relative L2 {metrics['rel_l2']} exceeds {limit}")


def compare(state, root):
    reference = read_reference(root, "energy")
    reference_collider = read_reference(root, "contact").NewtonCollider
    for pool in state["pools"].values():
        collider = pool.collider
        args = (collider.contacts, pool.model.mass.dtype)
        old = reference_collider.unpack(collider, *args)
        new = collider.unpack(*args)
        for key, value in vars(old).items():
            if value is not None:
                torch.testing.assert_close(getattr(new, key), value, rtol=0, atol=0)
    a, counts = evaluate(state, reference)
    repeat, _ = evaluate(state, reference)
    b, _ = evaluate(state)
    stats = errors(a, b)
    check_errors(stats)
    return dict(pools=counts, reference_repeat=errors(a, repeat), optimized=stats)
