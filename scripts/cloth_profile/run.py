# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare cloth detectors at fixed positions and in a captured SolverNeDO step.

Run from the repository root with the upstream NeDO checkout on PYTHONPATH.
See README.md for pins, trace format and scope of each measurement.
"""

import argparse
import gzip
import hashlib
import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import newton
import numpy as np
import probes
import torch
import triton
import warp as wp
from nedo.collision import hash as upstream
from nedo.collision.topology import contact_filter_keys

from newton_neural._src.nedo.vbd_access import self_contact_filters
from newton_neural.nedo import SolverNeDO
from newton_neural.tests.fixtures import layered_cloth_model

HERE = Path(__file__).resolve().parent
BASE = "951066fea3077f4bc02deb338ba2a5807f332f9a"
NEDO = "7fdfb8c074c44d8257089f992e37cb431ed58933"
DEVICE = torch.device("cuda:0")
EPS = 1e-5


def scene(name):
    if name == "sheets":
        m = layered_cloth_model(DEVICE, 0.003, cells=24)
        return m, m.particle_q, 0.010, (32, 64)
    with np.load(HERE / "sphere.npz") as data:
        builder = newton.ModelBuilder(up_axis=newton.Axis.Y)
        builder.add_cloth_mesh(
            pos=wp.vec3(0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(0.0),
            vertices=data["rest"].tolist(),
            indices=data["faces"].ravel().tolist(),
            density=0.4,
            tri_ke=20.0,
            tri_ka=40.0,
            tri_kd=0.0,
            edge_ke=0.003,
            edge_kd=0.0,
        )
        builder.color()
        m = builder.finalize(device=str(DEVICE))
        start = wp.clone(m.particle_q)
        start.assign(data[name])
    return m, start, 0.007, (256, 512)


def capture(fn):
    fn()
    torch.cuda.synchronize()
    with wp.ScopedCapture(device=str(DEVICE)) as cap:
        fn()
    return lambda: wp.capture_launch(cap.graph)


def measure(fn, batches, number, sync_each=False):
    for _ in range(15):
        fn()
    torch.cuda.synchronize()
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    gpu, wall = [], []
    for _ in range(batches):
        begin.record()
        t = time.perf_counter_ns()
        for _ in range(number):
            fn()
            if sync_each:
                torch.cuda.synchronize()
        end.record()
        end.synchronize()
        wall.append((time.perf_counter_ns() - t) / 1000 / number)
        gpu.append(begin.elapsed_time(end) * 1000 / number)
    return {"replays": number, "event_us": gpu, "wall_us": wall}


def trace(fn, path, repeats=5):
    """Keep ordered GPU activities, including copies and fills. Exclude host stack and paths."""
    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile() as prof:
        for i in range(repeats):
            with torch.profiler.record_function(f"sample_{i}"):
                fn()
                torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        target = str(Path(tmp) / "trace.json")
        prof.export_chrome_trace(target)
        events = json.loads(Path(target).read_text())["traceEvents"]
    gpu = sorted((x for x in events if x.get("cat") in {"kernel", "gpu_memset", "gpu_memcpy"}), key=lambda x: x["ts"])
    samples = []
    for i in range(repeats):
        span = next(x for x in events if x["name"] == f"sample_{i}")
        rows = [x for x in gpu if span["ts"] <= x["ts"] < span["ts"] + span["dur"]]
        assert rows, "Missing GPU activities. Check CUPTI support."
        samples.append(
            [
                [
                    round(x["ts"] - rows[0]["ts"], 3),
                    x["dur"],
                    x["name"],
                    *[x["args"].get(k) for k in ("stream", "grid", "block", "registers per thread")],
                ]
                for x in rows
            ]
        )
    assert sum(map(len, samples)) == len(gpu) and len({len(s) for s in samples}) == 1
    with gzip.open(path, "wt") as f:
        json.dump(samples, f, separators=(",", ":"))


def record(args, results, tag, fn, *, step=False, profile=True):
    n = args.steps if step else args.queries
    entry = measure(fn, args.batches, n)
    results[tag] = entry
    print(tag, round(median(entry["event_us"]), 2), "us", flush=True)
    if profile and args.trace:
        trace(fn, args.out / f"{tag}.json.gz")


def keys(a, b):
    pairs = np.sort((a.astype(np.int64) << 32) | b.astype(np.int64))
    assert np.all(pairs[1:] != pairs[:-1]), "duplicate pairs"
    return pairs


def check(counts, cap):
    stats = {
        "total": int(counts.sum()),
        "max": int(counts.max()),
        "capacity": cap,
        "overflow": int((counts > cap).sum()),
    }
    assert not stats["overflow"] and counts.min() >= 0, stats
    return stats


def validate(info, reference, *, exact=True):
    result = []
    for kind, ref in zip(("vertex_colliding_triangles", "edge_colliding_edges"), reference, strict=True):
        counts = getattr(info, kind + "_count").numpy()
        offsets = getattr(info, kind + "_offsets").numpy()
        cap = int(offsets[1])
        assert np.all(np.diff(offsets) == cap)
        stats = check(counts, cap)
        pairs = getattr(info, kind).numpy().reshape(len(counts), cap, 2)
        a, b = pairs[np.arange(cap) < counts[:, None]].T
        assert np.array_equal(a, np.repeat(np.arange(len(counts)), counts))
        found = keys(a, b)
        stats.update(
            diff=int(np.setxor1d(found, ref, assume_unique=True).size), sha256=hashlib.sha256(found).hexdigest()
        )
        if exact:
            assert not stats["diff"], stats
        result.append(stats)
    return result


def standalone(args, results, model, start, radius):
    faces = wp.to_torch(model.tri_indices).long()
    edges = wp.to_torch(model.edge_indices)[:, 2:].long().contiguous()
    vt, ee = contact_filter_keys(faces, edges, model.particle_count, 2)
    detector = upstream.Detector(
        SimpleNamespace(faces=faces, edges=edges, vertex_triangle_filter=vt, edge_edge_filter=ee)
    )
    x = wp.to_torch(start)
    query = detector.get_query(x, radius, EPS, capture=True)
    summary = query.run(x).tolist()
    results["upstream_rows"] = [check(slot.counts.cpu().numpy(), slot.capacity) for slot in query.slots]
    v, t, a, b = (z.cpu().numpy() for z in query.pairs(summary).tensors())
    reference = (keys(v, t), keys(np.concatenate([a, b]), np.concatenate([b, a])))
    record(args, results, "upstream", lambda: query.run(x))
    # Use torch capture for allocating operations. Reuse fixed sizes for this input only.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        storage = query.pairs(summary)
    record(args, results, "pack", graph.replay)
    assert storage is not None
    record(args, results, "detect_host", lambda: detector.detect(x, radius, edge_eps=EPS), profile=False)
    return reference, detector


def experiment(args, results, case, method, old, variants, reference, detector):
    model, start, radius, caps = case
    solver = SolverNeDO(
        model,
        iterations=10,
        precision="fp32",
        particle_enable_self_contact=True,
        particle_self_contact_detector="newton" if method == "bvh" else "nedo",
        particle_self_contact_margin=radius / 2,
        particle_self_contact_gap=radius / 2,
        particle_vertex_contact_buffer_size=caps[0],
        particle_edge_contact_buffer_size=caps[1],
        particle_edge_parallel_epsilon=EPS,
    )
    info = solver.trimesh_collision_info
    if method == "warp":
        solver._grid_detector = old.GridDetector(model, info, self_contact_filters(solver), EPS)
    if method == "directed":
        solver._grid_detector.queries[1].undirected = False
    state, out, ctl = model.state(), model.state(), model.control()

    def restore():
        state.particle_q.assign(start)
        state.particle_qd.zero_()

    def step():
        restore()
        solver.step(state, out, ctl, None, 1 / 300)

    def query():
        solver._collision_detection_penetration_free(state, reset_reference=False)

    restore()
    run = capture(query)
    run()
    stats = validate(info, reference)
    results[method + "_rows"] = stats
    record(args, results, method, run)
    results[method]["sync_wall_us"] = measure(run, args.batches, args.queries, True)["wall_us"]
    if method != "directed":
        full = capture(step)
        record(args, results, method + "_step", full, step=True)
        assert np.isfinite(out.particle_q.numpy()).all()
        # Inspect both checkpoints in a separate eager step. No host reads in timed graphs.
        checkpoints = []
        original = solver._collision_detection_penetration_free

        def checked(*a, **kw):
            original(*a, **kw)
            x = wp.to_torch(state.particle_q)
            v, t, a, b = (z.cpu().numpy() for z in detector.detect(x, radius, edge_eps=EPS).tensors())
            ref = keys(v, t), keys(np.concatenate([a, b]), np.concatenate([b, a]))
            checkpoints.append(validate(info, ref, exact=False))

        with patch.object(solver, "_collision_detection_penetration_free", checked):
            step()
        assert len(checkpoints) == 2
        results[method + "_step"]["checkpoints"] = checkpoints
        restore()
    if args.probes and method != "directed":
        for stage in probes.STAGES:
            tag = method + "_" + stage
            with probes.substitute(method, old, variants[:2], stage):
                probe = capture(query)
            record(args, results, tag, probe, profile=False)
            counts = [
                int(c.numpy().sum()) for c in (info.vertex_colliding_triangles_count, info.edge_colliding_edges_count)
            ]
            results[tag]["counts"] = counts
            if stage == "hits":
                assert [counts[0], counts[1] * (2 if method == "triton" else 1)] == [s["total"] for s in stats]
        with probes.no_topology(solver, method):
            unfiltered = capture(query)
        unfiltered()
        record(args, results, method + "_no_topology", unfiltered, profile=False)
        results[method + "_no_topology"]["rows"] = validate(info, reference, exact=False)
        if method == "warp":
            for size in (32, 64, 128):
                with probes.block_size(old, size):
                    changed = capture(query)
                changed()
                validate(info, reference)
                record(args, results, method + f"_block{size}", changed, profile=False)
        if method in ("bvh", "warp"):
            with probes.skip_clear(info):
                no_clear = capture(query)
            info.edge_colliding_edges.fill_(-9)
            info.vertex_colliding_triangles.fill_(-9)
            no_clear()
            validate(info, reference)
            record(args, results, method + "_no_clear", no_clear, profile=False)
            with probes.substitute(method, old, (variants[2], None), "late"):
                late = capture(query)
            late()
            validate(info, reference)
            record(args, results, method + "_late", late, profile=False)
    if method == "bvh":
        # Diagnose sensitivity to BVH quality. Rebuild once outside the timed refits.
        solver.rebuild_bvh(state)
        rebuilt = capture(query)
        rebuilt()
        validate(info, reference)
        record(args, results, "rebuilt", rebuilt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["sheets", "120", "1050"], choices=["sheets", "120", "1050"])
    parser.add_argument("--out", type=Path, default=Path(".cache/cloth"))
    parser.add_argument("--batches", type=int, default=7)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--trace", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--probes", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    nedo = Path(upstream.__file__).resolve().parents[2]
    assert subprocess.check_output(["git", "-C", nedo, "rev-parse", "HEAD"], text=True).strip() == NEDO
    subprocess.run(["git", "diff", "--exit-code", BASE, "--", "newton_neural", "uv.lock"], check=True)
    wp.init()
    env = {
        "base": BASE,
        "legacy": probes.OLD,
        "upstream": NEDO,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "warp": wp.__version__,
        "newton": newton.__version__,
        "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(),
        "driver": wp.get_cuda_driver_version(),
        "fixture": hashlib.sha256((HERE / "sphere.npz").read_bytes()).hexdigest(),
    }
    (root / "env.json").write_text(json.dumps(env, indent=2) + "\n")
    with tempfile.TemporaryDirectory() as tmp, torch.cuda.stream(wp.stream_to_torch(wp.get_stream(str(DEVICE)))):
        old = probes.legacy(tmp)
        variants = (*probes.make_probes(tmp, old), probes.late_filters(tmp, old)) if args.probes else None
        for name in args.cases:
            print(name, flush=True)
            args.out = root / name
            args.out.mkdir(exist_ok=True)
            case = scene(name)
            m, start, radius, _ = case
            results = {"sizes": [m.particle_count, m.tri_count, m.edge_count], "radius": radius}
            reference, detector = standalone(args, results, m, start, radius)
            for method in ("bvh", "warp", "triton", "directed"):
                experiment(args, results, case, method, old, variants, reference, detector)
                (args.out / "samples.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
