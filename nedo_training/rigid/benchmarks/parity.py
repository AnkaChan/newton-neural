"""Replay a live update of this trainer on the reference rigid A7 trainer, from one shared state.

The reference is the `training_runtime` of neio-rigid-training-speed, the trainer that this directory was ported
from. Its package is named `leco`, so both trainers load into one process. A replay copies the weights, the slots
of the weight optimizers, the poses, the histories, the model tensors and the frozen contacts of every pool, runs
one update in each trainer and compares what the update computes: the force and torque before the proposal, the
objective before and after it, the proposed poses and step scales, the gradient of every weight and the change of
every weight after Muon and AdamW.
"""
import copy
from dataclasses import fields, replace
import sys

import torch

from nedo_rigid.energy import body_gradient
from nedo_rigid.state import History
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


def reference_sim(ref, sim, network, **parts):
    """The reference trainer's world batch in the state of `sim`, with the reference network `network`."""
    model = sim.model
    values = {item.name: getattr(model, item.name) for item in fields(model) if item.name != "pairs"}
    loops = torch.arange(model.bodies, device=model.world.device)
    parent, child = model.pairs.unbind(1)
    edges = torch.stack((torch.cat((parent, child, loops)), torch.cat((child, parent, loops))))
    values["graph"] = ref["features"].MeshGraph.build(edges, model.bodies)
    other = ref["solver"].RigidSim(ref["model"].RigidModel(**values), network, **parts)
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
    """One update of this trainer on copies of the weights and of the optimizer slots. A pool with an update graph
    replays that graph, as the training loop does."""
    learned, optimizers = copy.deepcopy((state["learned"], state["optimizers"]))
    learned.zero_grad(set_to_none=True)
    data, counts, gradients = {}, {}, None
    for name, pool in state["pools"].items():
        sim = copy.copy(pool.sim)
        sim.network = learned
        force, initial = body_gradient(sim.model, *sim.candidate, sim.context)
        update = getattr(pool.sim, "update", None)
        if update is None:
            after, valid = sim.iterate()
            after.sum().backward()
        else:       # the graph reads the live sim and the live weights; both equal the copies
            after, valid = update.forward()
            gradient = [value.clone() for value in update.backward()]
            gradients = gradient if gradients is None else torch._foreach_add(gradients, gradient)
            sim.pending, pool.sim.pending = pool.sim.pending, None
        assert bool(valid.all()), name
        record(data, name, force, initial, after, sim, sim.pending[2].log_scale)
        counts[name] = dict(contacts=len(sim.context.contacts.world), joints=len(sim.model.joint_child),
                            resets=pool.resets, rods=0 if sim.model.rod_joint is None else len(sim.model.rod_joint))
    if gradients is not None:
        for parameter, gradient in zip(learned.network.parameters(), gradients, strict=True):
            parameter.grad = gradient
    finish(data, learned.network, optimizers, state["global_worlds"])
    return data, counts


class FloatNetwork:
    """The float32 optimizer between float64 inputs and outputs."""

    def __init__(self, learned):
        self.learned = learned

    def propose(self, features, log_scale, topology):
        direction, new_log_scale = self.learned.propose(features.float(), log_scale.float(), topology)
        return direction.double(), new_log_scale.double()

    def __getattr__(self, name):
        return getattr(self.learned, name)


def evaluate_double(state):
    """The same update with the model, the state and the objective in float64: the values that the float32
    trainers approximate. The network stays in float32; the stiff terms are in the objective."""
    learned = copy.deepcopy(state["learned"])
    learned.zero_grad(set_to_none=True)
    double = lambda value: value.double() if torch.is_tensor(value) and value.is_floating_point() else value
    data = {}
    for name, pool in state["pools"].items():
        sim = copy.copy(pool.sim)
        sim.network, sim.model = FloatNetwork(learned), sim.model.to(dtype=torch.float64)
        context = replace(sim.context, **{key: double(value) for key, value in vars(sim.context).items() if key != "contacts"})
        context.contacts = replace(context.contacts, **{key: double(value) for key, value in vars(context.contacts).items()})
        x, q = (double(value) for value in sim.candidate)
        history = History(*(None if value is None else value.double() for value in vars(sim.history).values()))
        force, initial = body_gradient(sim.model, x, q, context)
        after, valid, _, new_x, new_q, _, _, log_scale, _ = sim.proposal(x, q, context, history, sim.frozen)
        after.sum().backward()
        sim.pending = (new_x, new_q)
        record(data, name, force, initial, after, sim, log_scale)
    for key, parameter in learned.network.named_parameters():
        data["grad/" + key] = parameter.grad.clone() / state["global_worlds"]
    return data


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


STEP = ("x", "q", "v", "w", "time", "last_acceleration", "dof_value", "target_x", "target_q", "start_x", "start_q",
        "start_dof", "start_dof_rate", "candidate_x", "candidate_q", "last_gradient", "last_update", "log_scale", "older",
        "contact_point0", "contact_normal")


def step_state(sim, squeeze=False):
    """What the end of a time step and the start of the next one leave in a sim."""
    context, history = sim.context, sim.history
    data = {name: getattr(sim, name) for name in ("x", "q", "v", "w", "time", "last_acceleration", "dof_value")}
    data.update({name: getattr(context, name) for name in ("target_x", "target_q", "start_x", "start_q", "start_dof")})
    data.update(start_dof_rate=context.start_dof_rate, candidate_x=sim.candidate[0], candidate_q=sim.candidate[1],
                last_gradient=history.last_gradient, last_update=history.last_update, older=history.older,
                log_scale=history.log_scale[:, 0] if squeeze else history.log_scale)
    # Two collision calls give the same contacts in another order: compare sums per world.
    contacts, worlds = context.contacts, sim.model.worlds
    per_world = lambda value: value.new_zeros((worlds, *value.shape[1:])).index_add_(0, contacts.world, value)
    data.update(contact_count=per_world(torch.ones_like(contacts.margin)), contact_point0=per_world(contacts.point0),
                contact_normal=per_world(contacts.normal))
    return {name: value.detach().clone().double().nan_to_num(0.) for name, value in data.items() if value is not None}


def compare_step(state, ref):
    """End the time step of every third world and start its next step, in the reference trainer and in this one,
    from one state. The reference solves the free spin with LAPACK in float32 and this trainer in closed form."""
    result = {}
    for name, pool in state["pools"].items():
        sim = pool.sim
        worlds = torch.arange(sim.model.worlds, device=sim.x.device) % 3 == 0
        generator = sim.pose_generator.get_state()

        def run(other, reference=False):
            other.pose_generator = torch.Generator(device=sim.x.device)
            other.pose_generator.set_state(generator)
            other.pose_counts, other.iteration, other.dahl = sim.pose_counts.clone(), sim.iteration.clone(), sim.dahl
            other.finish(worlds)
            other.prepare(worlds)
            return dict(step_state(other, reference), iteration=other.iteration.double(), pose_counts=other.pose_counts.double())

        net = ref["network"].LearnedOptimizer(**state["learned"].training_config).cuda()
        expected = run(reference_sim(ref, sim, net, collider=sim.collider, driver=sim.driver), True)
        paths = dict(integrated=copy.copy(sim))
        if sim.replays is not None:     # the eager functions as well as their replays
            paths["integrated_eager"] = copy.copy(sim)
            paths["integrated_eager"].replays = None
        for label, other in paths.items():
            actual = run(other)
            assert set(actual) == set(expected), (sorted(actual), sorted(expected))
            result.setdefault(label, {})[name] = {
                key: float((actual[key] - expected[key]).norm() / expected[key].norm().clamp_min(1e-30)) for key in expected}
    return result


def errors(a, b, groups=GROUPS):
    stats = {}
    for group in groups:
        keys = [k for k in a if k.startswith(group + "/") or k.endswith("/" + group)]
        x, y = [torch.cat([d[k].reshape(-1) for k in keys]).double() for d in (a, b)]
        diff = x - y
        assert torch.isfinite(diff).all()
        stats[group] = dict(max_abs=float(diff.abs().max()), rel_l2=float(diff.norm() / x.norm().clamp_min(1e-30)),
                            reference_max_abs=float(x.abs().max()), elements=x.numel())
    return stats


def check_errors(result, limit=1e-5):
    """Raise when the integrated update is further from the reference than the gate allows. `limit`: relative L2
    of every group but the weight change."""
    for group, metrics in result["integrated"].items():
        if group == "delta":
            # Muon casts its matrix update to bfloat16 inside the optimizer: a rounding that flips moves one
            # element by 1/256 of its size. The reference shows this noise against its own repeat.
            bound = max(.005, 3 * result["reference_repeat"]["delta"]["rel_l2"], 10 * limit)
        else:
            bound = limit
        if metrics["rel_l2"] > bound:
            raise AssertionError(f"{group}: relative L2 {metrics['rel_l2']} exceeds {bound}")
    for label, pools in result["step"].items():
        for pool, metrics in pools.items():
            for name, value in metrics.items():
                if not value <= 1e-4:
                    raise AssertionError(f"step of {pool} ({label}), {name}: relative L2 {value} exceeds 1e-4")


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
    truth = evaluate_double(state)
    return dict(pools=counts, reference_repeat=errors(a, repeat), integrated=errors(a, b), step=compare_step(state, ref),
                float64=dict(reference=errors(truth, a, GROUPS[:-1]), integrated=errors(truth, b, GROUPS[:-1])))
