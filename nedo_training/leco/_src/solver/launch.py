"""Reuse Warp array descriptors and packed kernel arguments."""
import warp as wp


class KernelCache:
    def __init__(self, *, max_blocks=0):
        self.arrays = {}
        self.commands = {}
        self.max_blocks = max_blocks

    def array(self, name, tensor, dtype=None):
        tensor = tensor.contiguous()
        cached = self.arrays.get(name)
        if cached is None or cached[0] is not tensor:
            cached = tensor, wp.from_torch(tensor, dtype=dtype, requires_grad=False)
            self.arrays[name] = cached
        return cached[1]

    def launch(self, kernel, count, inputs):
        cached = self.commands.get(kernel)
        if cached is None:
            command = wp.launch(kernel, count, inputs=inputs, device=inputs[0].device,
                                record_cmd=True, max_blocks=self.max_blocks if kernel.grid_stride else 0)
        else:
            command, old_count, old_inputs = cached
            if count != old_count:
                command.set_dim(count)
            for index, (value, old) in enumerate(zip(inputs, old_inputs)):
                if value is not old and (isinstance(value, wp.array) or value != old):
                    command.set_param_at_index(index, value)
        self.commands[kernel] = command, count, list(inputs)
        command.launch()
