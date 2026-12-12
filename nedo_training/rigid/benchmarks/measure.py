"""Measure the unmodified trainer at effective-update boundaries, after GPU synchronization."""
import cProfile
import json
import os
from pathlib import Path
import pstats
import sys
import time

start = time.perf_counter()
import train_rigid as trainer
import torch
import nedo_rigid
from phases import PhaseTimers

runtime = Path.cwd()
assert Path(trainer.__file__).parent == runtime and Path(nedo_rigid.__file__).parent.parent == runtime
print("Benchmark imports", trainer.__file__, nedo_rigid.__file__)
output = Path(sys.argv[sys.argv.index("--output") + 1])
ranks = int(os.environ["WORLD_SIZE"])
if ranks > 1:
    output = output / f"rank-{os.environ['RANK']}"
warmup = int(os.getenv("BENCH_WARMUP", "8"))
count = int(os.getenv("BENCH_UPDATES", "40"))
capture_seconds = []
if True:
    from nedo_rigid import training_graph
    original_capture = training_graph.capture_training_energy

    def timed_capture(sim, **kwargs):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        objective = original_capture(sim, **kwargs)
        torch.cuda.synchronize()
        capture_seconds.append(time.perf_counter() - begin)
        return objective

    training_graph.capture_training_energy = timed_capture
num_profile = int(os.getenv("BENCH_PROFILE", "0"))
original_rate = trainer.learning_rate
prof = cProfile.Profile()
phases = PhaseTimers()
times = {}
first = None
finished_masks = []
trace = None
trace_steps = int(bool(os.getenv("BENCH_TRACE")))
profile_end = warmup + count + num_profile


class Finished(Exception):
    pass


def learning_rate(schedule, update):
    global first, trace
    if first is None:
        first = update
    tick = update - first
    if os.getenv("BENCH_PARITY_REFERENCE") and tick in (0, 5, 15):
        from parity import check_errors, compare
        path = output / f"parity-{update}.json"
        if not path.exists():
            result = compare(sys._getframe(1).f_locals, os.environ["BENCH_PARITY_REFERENCE"])
            path.write_text(json.dumps(result, indent=2))
            if os.getenv("BENCH_PARITY_GATE", "1") != "0":
                check_errors(result, float(os.getenv("BENCH_PARITY_LIMIT", "1e-5")))
    if tick in (0, warmup, warmup + count, profile_end, profile_end + trace_steps) and tick not in times:
        if ranks > 1:
            torch.distributed.barrier()
        torch.cuda.synchronize()
        times[tick] = time.perf_counter()
        if tick == warmup:
            for pool in sys._getframe(1).f_locals["pools"].values():
                original_finish = pool.sim.finish
                def finish(worlds, fn=original_finish):
                    finished_masks.append(worlds)
                    return fn(worlds)
                pool.sim.finish = finish
            torch.cuda.reset_peak_memory_stats()
        if tick == warmup + count:
            elapsed = times[tick] - times[warmup]
            state = sys._getframe(1).f_locals
            worlds = state["global_worlds"]
            local_worlds = sum(pool.model.worlds for pool in state["pools"].values())
            finished = sum(int(mask.sum()) for mask in finished_masks)
            totals = torch.tensor([local_worlds, finished], device="cuda")
            if ranks > 1:
                torch.distributed.all_reduce(totals)
            assert int(totals[0]) == worlds
            result = dict(worlds=worlds, ranks=ranks, warmup=warmup, updates=count, init_s=times[0]-start,
                          warmup_s=times[warmup]-times[0], elapsed_s=elapsed, updates_s=count/elapsed,
                          world_iterations_s=count*worlds/elapsed, peak_allocated=torch.cuda.max_memory_allocated(),
                          peak_reserved=torch.cuda.max_memory_reserved(), skipped=state["skipped"],
                          capture_s=capture_seconds, device=torch.cuda.get_device_name(), torch=torch.__version__, first=first)
            result["finished_world_steps_s"] = int(totals[1]) / elapsed
            print("MEASURE", result)
            (output / "benchmark.json").write_text(json.dumps(result, indent=2))
            if num_profile:
                phases.install()
                prof.enable()
        if tick == profile_end:
            if num_profile:
                prof.disable()
                (output / "phases.json").write_text(json.dumps(phases.results(), indent=2))
                prof.dump_stats(output / "profile.pstats")
                with (output / "profile.txt").open("w") as stream:
                    pstats.Stats(prof, stream=stream).strip_dirs().sort_stats("cumtime").print_stats(120)
            if trace_steps:
                trace = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                          torch.profiler.ProfilerActivity.CUDA], profile_memory=True)
                trace.start()
        if tick == profile_end + trace_steps:
            if trace is not None:
                trace.stop()
                trace.export_chrome_trace(str(output / "update.trace.json.gz"))
                events = trace.key_averages()
                (output / "operators.txt").write_text(events.table(sort_by="self_cpu_time_total", row_limit=75))
                (output / "operators_gpu.txt").write_text(events.table(sort_by="self_cuda_time_total", row_limit=75))
            raise Finished
    return original_rate(schedule, update)


trainer.learning_rate = learning_rate
try:
    trainer.main()
except Finished:
    torch.distributed.destroy_process_group()
