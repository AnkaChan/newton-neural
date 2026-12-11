"""Replay a fixed-topology network forward without Python kernel dispatch."""

import torch

from ..sim.state import History


def _history_fields(history):
    """Tensor fields of a history; `older` exists only with network.history_window > 1."""
    return [name for name in ('last_gradient', 'last_update', 'log_scale', 'older') if getattr(history, name) is not None]


class InferenceGraph:
    def __init__(self, network, inputs):
        self.inputs = {name: value.clone() if isinstance(value, torch.Tensor) else value
                       for name, value in inputs.items()}
        self.fields = _history_fields(inputs['history'])
        self.inputs['history'] = History(**{name: getattr(inputs['history'], name).clone() for name in self.fields})
        self.names = [name for name, value in inputs.items() if isinstance(value, torch.Tensor)]
        self.buffers = self.tensors(self.inputs)
        self.sources = [(value, value._version) for value in self.tensors(inputs)]
        stream = torch.cuda.Stream(device=inputs['gradient'].device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(3):
                network(**self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream), torch.no_grad():
            self.update, self.history = network(**self.inputs)

    def tensors(self, inputs):
        return [inputs[name] for name in self.names] + [getattr(inputs['history'], name) for name in self.fields]

    def __call__(self, inputs):
        targets, sources = [], []
        for i, value in enumerate(self.tensors(inputs)):
            previous, version = self.sources[i]
            if value is not previous or value._version != version:
                targets.append(self.buffers[i])
                sources.append(value)
                self.sources[i] = value, value._version
        if targets:
            torch._foreach_copy_(targets, sources)
        self.graph.replay()
        # State and callers own their outputs across subsequent replays.
        return self.update.clone(), History(**{name: getattr(self.history, name).clone() for name in self.fields})
