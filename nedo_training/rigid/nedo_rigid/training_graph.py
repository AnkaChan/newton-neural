"""CUDA graphs for the rigid training objective and its backward pass."""
from dataclasses import replace

import torch

from .energy import _body_terms, _contact_terms


class _ContactGraph:
    """Stage A7 contact rows for the current step. Grow capacity on demand."""

    def __init__(self):
        self.capacity = 0
        self.count = 0
        self.source = None
        self.scale = None
        self.fields = ()

    def terms(self, model, x, q, step):
        source = step.contacts
        if source is None or not len(source.world):
            return ()
        if not step.margin_contact:
            return tuple(_contact_terms(model, x, q, step).values())

        count = len(source.world)
        fields = self.fields if source is self.source else tuple(
            name for name, value in vars(source).items() if value is not None
        )
        if count > self.capacity or fields != self.fields:
            block = 256 if count > 256 else 32
            self.capacity = ((count + block - 1) // block) * block
            self.fields = fields
            buffers = {}
            # Two static world endpoints and zero margin give padding zero energy and force.
            for name in fields:
                value = getattr(source, name)
                fill = model.bodies if name in ("body0", "body1") else 0
                buffers[name] = value.new_full((self.capacity, *value.shape[1:]), fill)
            self.rows = replace(source, **buffers)
            self.count = 0
            self.source = None
            self.scale_buffer = x.new_tensor(step.contact_scale)
            self.scale = step.contact_scale
            template = replace(step, contacts=self.rows, contact_scale=self.scale_buffer)

            def evaluate(pos, rot, start_x, start_q):
                ctx = replace(template, start_x=start_x, start_q=start_q)
                return tuple(_contact_terms(model, pos, rot, ctx).values())

            sample = (x.detach().clone().requires_grad_(), q.detach().clone().requires_grad_(),
                      step.start_x.clone(), step.start_q.clone())
            self.replay = torch.cuda.make_graphed_callables(evaluate, sample, num_warmup_iters=1)

        if source is not self.source:
            for name in fields:
                dest = getattr(self.rows, name)
                dest[:count].copy_(getattr(source, name))
                if count < self.count:
                    dest[count:self.count].fill_(model.bodies if name in ("body0", "body1") else 0)
            self.source = source
            self.count = count
        if step.contact_scale != self.scale:
            self.scale_buffer.fill_(step.contact_scale)
            self.scale = step.contact_scale
        return self.replay(x, q, step.start_x, step.start_q)


def capture_training_energy(sim, *, graph_contacts=True):
    """Reuse the eager FP32 kernels and their backward pass across solver iterations.

    The pool updates model tensors in place at reset. Context and candidate tensors
    change storage at prepare/accept, so they are explicit replay inputs. The trainer
    consumes each pose's backward before evaluating the next pose on this pool.
    """
    model, context = sim.model, sim.context
    fields = [name for name in ("target_x", "target_q", "start_x", "start_q", "start_dof",
                                "start_dof_rate", "rod_stress") if getattr(context, name) is not None]
    # Body topology is fixed. Contact capacity can change independently.
    template = replace(context, contacts=None)

    def fixed_terms(x, q, *values):
        step = replace(template, **dict(zip(fields, values, strict=True)))
        return tuple(_body_terms(model, x, q, step).values())

    sample = tuple(t.detach().clone().requires_grad_() for t in sim.candidate)
    sample += tuple(getattr(context, name).clone() for name in fields)
    replay = torch.cuda.make_graphed_callables(fixed_terms, sample, num_warmup_iters=1)

    contacts = _ContactGraph() if graph_contacts else None

    def objective(model, x, q, step):
        body = replay(x, q, *(getattr(step, name) for name in fields))
        contact = (contacts.terms(model, x, q, step) if contacts is not None
                   else _contact_terms(model, x, q, step).values())
        return torch.stack((*body, *contact)).sum(0)

    return objective


class _TrainingNetwork(torch.nn.Module):
    """Bind the fixed graph topology to the network whose parameters autograd must see."""

    def __init__(self, sim):
        super().__init__()
        self.net = sim.network
        self.model = sim.model
        self.scale_groups = sim.scale_groups

    def forward(self, features, log_scale):
        return self.net.forward_packed(features, self.model.graph, log_scale,
                                       self.model.lengths, self.model.world,
                                       scale_groups=self.scale_groups, unscaled_direction=True)


def network_proposal(sim, features, log_scale):
    graph = sim.network_replay
    if graph is None or graph.net is not sim.network:
        graph = _TrainingNetwork(sim)
        sim.network_replay = torch.cuda.make_graphed_callables(
            graph, (features.detach().clone(), log_scale.detach().clone()), num_warmup_iters=2)
    return sim.network_replay(features, log_scale)
