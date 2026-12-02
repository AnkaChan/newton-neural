# Warp inference: a shared layer to evaluate networks with Warp kernels

- Status: drafted 2026-12-02 with a first implementation on branch `ankac/neio-warp-inference`. Open for review.
- Source: the Warp backend of the NeIO port (`experiments/neio/warp_network.py` and `warp_optimizer.py`, commits `e812de1cb` and `2aff9356f` of branch `ankac/neio-port-impl`). A review of that code is a separate page.

## 1.1 Intent

The port has a Warp path for NeIO: the network, the node inputs, the update and the history run as Warp kernels. Its network part is not specific to NeIO. This chapter makes that part a shared layer of newton-neural, `WarpInference`, with NeIO as its first user. Other models of the package can use it for a network of linear layers, layer norms and activations.

## 1.2 Old and new

| | Port | This chapter |
|---|---|---|
| Place | `experiments/neio/warp_network.py`, class `WarpNetwork`, built for `NeIONetwork` only | `newton_neural/_src/core/warp_inference.py`, class `WarpInference`, built from layer methods; public in `newton_neural.models` |
| Network structure | Written a second time inside `WarpNetwork.__init__` | Recorded by the owner of the network: `record_warp_inference` next to `NeIONetwork.forward` |
| Switch | `inference="warp"` per optimizer; the solver tests it in six places | `backend="warp"` on `SolverNeIO`, beside `precision` and `compile`; the solver code has no branch on it |
| Check | Tests only | The first network call of every optimizer is compared with the eager PyTorch network in IEEE float32 (the existing first-call check, tolerance 1e-4) |
| Device | CUDA; the CPU build fails (a kernel argument is named `new`) | CUDA and CPU |
| Parameters that train | `wp.from_torch` gives every parameter a gradient array | Wrapped without gradient |
| Layer norm | `eps` fixed to 1e-5 | `eps` of the layer |
| Layer it does not have | Not checked | Raises `NotImplementedError` at build time |
| Node inputs, update, history | Warp kernels for the old rigid method and for the deformable method | PyTorch, as before. Not carried (fork 1) |
| Recorded force launches of the solver (`_LaunchCache`) | In the solver | Not carried (fork 2) |

## 1.3 Argument list

```python
WarpInference(
    device,                              # Warp device of every array of the evaluation
)
WarpInference.empty(rows, width)         # array [rows, width] that lives as long as the evaluation
WarpInference.view(tensor)               # Warp array on the memory of a contiguous tensor, no gradient
WarpInference.linear(
    x,                                   # input [rows, layer.in_features]
    layer,                               # nn.Linear with a bias, float32
    activation=None,                     # nn.SiLU, nn.GELU (exact), nn.Tanh or None
    *,
    skip=None,                           # array [rows, layer.out_features] added before the activation
)
WarpInference.layer_norm(x, layer)       # nn.LayerNorm over the columns, with weight and bias
WarpInference.sequential(x, layers)      # nn.Sequential of the layers above and nn.Identity
WarpInference.segment_mean(
    x,                                   # input [rows, width]
    offsets,                             # start of each segment in items, and the end of the last [segments + 1]
    items,                               # row indices, one segment after the other
    inv_count,                           # one over the row count of each segment [segments, 1]
    *,
    shared=False,                        # True for long segments: the threads of a block share one sum
)
WarpInference.launch(kernel, dim, inputs, *, block_dim=None)   # record a launch of an own kernel
WarpInference.run()                      # replay all launches

SolverNeIO(
    ...,
    precision=None,                      # as before
    compile=None,                        # as before
    backend=None,                        # "torch" (None) or "warp"; with "warp": precision "fp32", compile False
)
```

`backend` sits after `precision` and `compile`, the two deployment options that `SolverNeIO` shares with `NeRDStepper` (`newton_neural/_src/models/stepper.py:47`).

## 1.4 Input types

| Member | dtype and shape | Host counterpart | Meaning |
|---|---|---|---|
| `InferenceBackend.TORCH` | `StrEnum`, `"torch"` | `Precision` (`newton_neural/_src/core/precision.py:14`), same enum form | PyTorch evaluates the network |
| `InferenceBackend.WARP` | `StrEnum`, `"warp"` | none | `WarpInference` evaluates the network |

## 1.5 Data structures

| Attribute | dtype and shape | Meaning |
|---|---|---|
| `WarpInference.device` | `wp.Device` | Device of all arrays |
| `WarpInference._commands` | list of `wp.Launch` | The recorded launches, in build order |
| `WarpInference._owners` | list | Parameter views, index arrays and layer outputs; a recorded launch holds raw pointers |
| `LearnedOptimizer.backend` | `InferenceBackend` | Taken from the solver by `_deploy` |
| `SolverNeIO.backend` | `InferenceBackend` | Resolved value of the argument |

Constants of `warp_inference.py`, all from the port: `SMALL_ROW_COUNT` 16, `LANE_COUNT` 32, `MATRIX_BLOCK_DIM` 128, `DEFAULT_TILES` (16, 32, 384), `TUNED_TILES` for the layer widths 96 and 384 from `TUNED_ROW_COUNT` 256 rows.

## 1.6 Pseudo code

```
SolverNeIO.__init__(model, ..., precision, compile, backend)
    self.backend = InferenceBackend(backend, default "torch")
    if self.backend is WARP:
        if precision is given and is not "fp32":
            raise ValueError
        if compile is True:
            raise ValueError
        precision = "fp32"; compile = False
    resolve precision and compile as before

LearnedOptimizer._deploy(solver)                              # newton_neural/_src/neio/learned.py
    self.backend = solver.backend
    if self.backend is WARP:
        return                                                # the call is recorded when the graph exists
    build the PyTorch call as before

LearnedOptimizer._set_graph(pairs, node_count, group, free, node_world)
    build the graph and the history buffers as before
    if self.backend is WARP:
        self._deployed_call = self._record_warp_call()

LearnedOptimizer._record_warp_call()
    inference, features, direction = record_warp_inference(network, graph, log_scale, new_log_scale)
    return a function of the node inputs:
        copy the node inputs into features
        inference.run()
        return direction, new_log_scale                       # the same two tensors in every call

record_warp_inference(network, graph, log_scale, new_log_scale)   # newton_neural/_src/neio/network.py
    inference = WarpInference(device of the graph)
    hidden = inference.sequential(features, network.input_encoder)
    for block in network.blocks:
        mean = inference.segment_mean(inference.layer_norm(hidden, block.norm1), neighbours of each node)
        hidden = inference.linear(mean, block.projection, skip=hidden)
        wide = inference.linear(inference.layer_norm(hidden, block.norm2), block.mlp[0], GELU)
        hidden = inference.linear(wide, block.mlp[2], skip=hidden)
    hidden = inference.layer_norm(hidden, network.output_norm)
    direction = inference.linear(inference.linear(hidden, direction_head[0], SiLU), direction_head[2], Tanh)
    pooled = inference.segment_mean(hidden, nodes of each group, shared=True)
    head = inference.sequential(pooled, network.scale_head)
    inference.launch(add_scale_controller, [head, log_scale, new_log_scale])
    return inference, features, direction

WarpInference.linear(x, layer, activation, skip)              # newton_neural/_src/core/warp_inference.py
    if the layer has no bias or is not float32:
        raise NotImplementedError
    if x has at most SMALL_ROW_COUNT rows:
        record a launch with one block per output value        # its threads share the dot product
    else:
        tiles = TUNED_TILES for this layer shape if x has at least TUNED_ROW_COUNT rows, else DEFAULT_TILES
        record a launch with one block per tile                # tiled matrix products over the input chunks
    return the output array

LearnedOptimizer._network(features)                           # unchanged
    outputs = self._deployed_call(features, graph tensors, log_scale)
    if this is the first call:
        compare outputs with the eager PyTorch network in IEEE float32    # raises above 1e-4
    return outputs
```

All names exist today: `WarpInference`, `InferenceBackend` (`newton_neural/_src/core/warp_inference.py`), `record_warp_inference`, `add_scale_controller` (`newton_neural/_src/neio/network.py`), `LearnedOptimizer._deploy`, `_set_graph`, `_record_warp_call`, `_network` (`newton_neural/_src/neio/learned.py`), `SolverNeIO` (`newton_neural/_src/solvers/solver_neio.py`).

## 1.7 Measured

L40, torch 2.11.0+cu128, Warp 1.17.0, 10 iterations, one captured step, median of 7 samples of 10 replays (one run, GPU otherwise idle).

| Scene | PyTorch `fp32` | PyTorch `tf32` | PyTorch `tf32` compiled (default) | Warp `fp32` |
|---|---:|---:|---:|---:|
| Chain, 6 bodies | 3.09 ms | 3.27 ms | 3.03 ms | 2.93 ms |
| Cloth, 1,089 particles | 2.55 ms | 2.36 ms | 2.18 ms | 2.47 ms |
| Cloth, 10,201 particles | 6.27 ms | 5.13 ms | 4.88 ms | 6.83 ms |
| Cloth, 100,489 particles | 53.2 ms | 43.0 ms | 39.0 ms | 54.3 ms |

- The Warp network alone does not make the step faster. It equals PyTorch `fp32` and is behind `tf32` from 1,089 particles on.
- The port measured 2.30 ms against 0.69 ms on its chain. Its own phase times show where that came from: per iteration, the node inputs with the network went from 0.144 ms to 0.048 ms and the history from 0.061 ms to 0.008 ms, while the network alone went from 0.054 ms to 0.037 ms. The gain is the removal of the small PyTorch operators around the network (fork 1).
- Accuracy: direction and log step scale within 4e-7 of the eager PyTorch network in IEEE float32, on CUDA and on the CPU, for 1 to 5,000 nodes. PyTorch `tf32` is within 5e-4.
- First use with an empty kernel cache: 100 s on CUDA for the deformable network with 1,089 nodes (six kernels with tiled matrix products), 1.7 s for the rigid network with 6 bodies, under 4 s on the CPU. With a warm cache: under 1 s.

## 1.8 Forks

| Fork | Switch | Options | Ablation entry |
|---|---|---|---|
| 1. Node inputs, update and history as Warp kernels | none | Not carried (this chapter): the port's rigid kernels implement the rigid method that was removed, so they must be written again for the retrained method. Carry the deformable kernels now and write the rigid ones. | Step time per scene, with and without |
| 2. Recorded force launches of the solver (`_LaunchCache`) | none | Not carried (this chapter): it changes the eager step only (the port measured 8 % and 4 % in a captured step). Carry it. | Eager and captured step time |
| 3. Name and place of the switch | `SolverNeIO` argument | `backend` on the solver with `InferenceBackend` (this chapter); `inference` per optimizer, as the port; a value of `compile`. | none |
| 4. Default backend | `backend=None` | PyTorch with `tf32` (this chapter, as ruled on 2026-12-02); Warp for small models. | Table of 1.7 |
| 5. Tile sizes | constants of `warp_inference.py` | The port's values, measured on an L40 for the widths 96 and 384 (this chapter); one default for all; a measurement at build time. | Step time per tile choice |
| 6. `NeRDStepper` | none | Not wired (this chapter): its network has attention, a normalizer and an integration step that `WarpInference` does not have. A test runs the layers of `BackboneMLP` through `sequential`. Wire it for `BackboneMLP` first. | Step time of `SolverNeRD` |
| 7. 16-bit matrix products in Warp | none | Not used (this chapter). Warp documents `tile_matmul` for `fp16` and `bf16`; not measured here. | Step time and accuracy |
| 8. Public place | `newton_neural.models` | Beside `Precision` (this chapter); a module of its own. | none |

## 1.9 Open questions for the reviewer

1. Is fork 1 the next step? Without it the Warp backend gives no speed.
2. Is `backend` on the solver the right switch, or do you want it per optimizer?
3. Should `WarpInference` serve `NeRDStepper` in this branch, or in a later one?
4. Is 100 s of first-use compile time acceptable for an option that is off by default?
5. Should the tile table stay as measured constants, or become one default?
