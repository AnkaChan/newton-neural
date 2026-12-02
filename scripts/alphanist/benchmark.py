# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure a live policy rollout and its captured physics without changing the solver."""

import time

import numpy as np
import torch
import warp as wp


def measure(raw, env, policy, obs, steps, warmup=10):
    """Time additional actions after evaluation; exclude compilation, diagnostics and warmup."""
    backend = raw.sim.backend_manager.backend
    ticks = backend.decimation if backend.handles_decimation() else 1
    expected_replays = raw.cfg.decimation // ticks
    key_expected = ("simulate", ticks)
    stream = wp.stream_to_torch(wp.get_stream(backend.device))
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(expected_replays)
    ]
    original = backend._launch
    recording, calls, valid = False, 0, True
    physics_ms, wall_ms, replays = [], [], []

    def timed_launch(key, fn):
        nonlocal calls, valid
        if not recording:
            return original(key, fn)
        index = calls
        calls += 1
        if key != key_expected or key not in backend.graphs or index >= len(events):
            valid = False
            return original(key, fn)
        start, end = events[index]
        start.record(stream)
        original(key, fn)
        end.record(stream)

    backend._launch = timed_launch
    try:
        with torch.inference_mode():
            for sample in range(warmup + steps):
                recording = sample >= warmup
                calls, valid = 0, True
                torch.cuda.synchronize(raw.device)
                started = time.perf_counter()
                obs, _, dones, _ = env.step(policy(obs))
                policy.reset(dones)
                torch.cuda.synchronize(raw.device)
                elapsed_ms = (time.perf_counter() - started) * 1000
                if recording:
                    wall_ms.append(elapsed_ms)
                    replays.append(calls)
                    if valid and calls == expected_replays:
                        physics_ms.append(sum(start.elapsed_time(end) for start, end in events))
    finally:
        backend._launch = original
    if not physics_ms:
        raise RuntimeError("No complete captured physics actions were measured")
    if not np.isfinite(backend.state_0.body_q.numpy()).all():
        raise RuntimeError("Nonfinite body state during benchmark")
    if not np.isfinite(backend.state_0.body_qd.numpy()).all():
        raise RuntimeError("Nonfinite body velocity during benchmark")
    return {
        "gpu": torch.cuda.get_device_name(raw.device),
        "num_envs": raw.num_envs,
        "policy_dt_s": float(raw.step_dt),
        "physics_substeps_per_action": raw.cfg.decimation * backend.num_substeps,
        "warmup_actions": warmup,
        "sample_actions": steps,
        "physics_sample_actions": len(physics_ms),
        "physics_excluded_actions": steps - len(physics_ms),
        "graph_replays_per_action": expected_replays,
        "physics_batch_action_median_ms": float(np.median(physics_ms)),
        "physics_batch_action_p95_ms": float(np.percentile(physics_ms, 95)),
        "physics_env_steps_per_s": raw.num_envs * 1000 / float(np.median(physics_ms)),
        "rollout_batch_action_median_ms": float(np.median(wall_ms)),
        "rollout_batch_action_p95_ms": float(np.percentile(wall_ms, 95)),
        "rollout_env_steps_per_s": raw.num_envs * 1000 / float(np.mean(wall_ms)),
        "physics_ms_samples": physics_ms,
        "rollout_ms_samples": wall_ms,
        "graph_replay_counts": replays,
        "method": (
            "CUDA events around existing physics graph replays, summed per policy action; excludes policy, "
            "observations, rewards and resets outside those graphs. Actions with recapture or extra graph "
            "replays are excluded from physics statistics. Synchronized rollout wall time includes policy, "
            "environment step, resets and timing instrumentation. Both exclude compilation and warmup. "
            "One env-step is one 40 ms policy action per environment, not one physics substep."
        ),
    }
