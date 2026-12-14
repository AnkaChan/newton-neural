# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Build count-only variants of the pinned detector kernels for diagnostic replays.

Keep launch geometry and all work before each cut. The compiler can change register
use or simplify loops. These variants measure sensitivity, not additive stage times.
"""

import importlib.util
import inspect
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from newton._src.geometry import tri_mesh_collision as mesh

from newton_neural._src.nedo import hash_kernels

OLD = "f00bf659bf714103a3be9bc0dfd01d9d2bd3b3c9"
STAGES = ("raw", "pre_distance", "hits")


def load(directory, name, source):
    path = Path(directory) / (name + ".py")
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def legacy(directory):
    source = subprocess.check_output(["git", "show", f"{OLD}:newton_neural/_src/nedo/collision.py"], text=True)
    source = source.replace(
        "from .vbd_access import TriMeshCollisionInfo, binary_search,",
        "from newton._src.geometry.broad_phase_common import binary_search\n"
        "from newton_neural._src.nedo.vbd_access import TriMeshCollisionInfo,",
    )
    return load(directory, "legacy_grid", source)


def prefix(text, marker):
    if text.count(marker) != 1:
        raise ValueError(f"Unexpected source around {marker!r}. Check dependency pins.")
    return text.split(marker)[0]


def native(stage, vt):
    kernel = mesh.vertex_triangle_collision_detection_kernel if vt else mesh.edge_colliding_edges_detection_kernel
    count, output, index = (
        ("vertex_num_collisions", "vertex_colliding_triangles_count", "v_index")
        if vt
        else ("edge_num_collisions", "edge_colliding_edges_count", "e_index")
    )
    marker = {
        "raw": "t1 = tri_indices[tri_index, 0]" if vt else "e1_v0 = edge_indices[colliding_edge_index, 2]",
        "pre_distance": "u1 = pos[t1]" if vt else "e1_v0_pos = pos[e1_v0]",
        "hits": "# record v-f collision to vertex"
        if vt
        else "edge_buffer_offset = edge_colliding_edges_offsets[e_index]",
    }[stage]
    start = prefix(inspect.getsource(kernel.func), marker)
    start = start.replace("def " + kernel.func.__name__ + "(", f"def {stage}_{'vt' if vt else 'ee'}(")
    return start + f"{count} += 1\n    {output}[{index}] = {count}\n\n"


def make_probes(directory, old):
    source = """import warp as wp
from newton._src.geometry.kernels import binary_search, triangle_closest_point, vertex_adjacent_to_triangle
from legacy_grid import _cell, _cell_width, _distance, _key
wp.set_module_options({"enable_backward": False})

"""
    triton = prefix(Path(hash_kernels.__file__).read_text(), "@triton.jit\ndef query_contacts(")
    for stage in STAGES:
        source += native(stage, True) + native(stage, False)
        marker = {"raw": "other = order[index]", "pre_distance": "distance = _distance(", "hits": "nearest = wp.min("}[
            stage
        ]
        start = prefix(inspect.getsource(old._query_contacts.func), marker)
        source += (
            start.replace("def _query_contacts(", f"def {stage}_grid(") + "count += 1\n    counts[source] = count\n\n"
        )

        # Undirected EE counts forward hits only. Filter lookup is after distance in Triton.
        marker = {
            "raw": "count = tl.full(",
            "pre_distance": "if VERTEX_TRIANGLE:\n                    distance =",
            "hits": "# Keep full counts",
        }[stage]
        start = prefix(inspect.getsource(hash_kernels.query_contacts.fn), marker)
        tail = {
            "raw": "count = total",
            "pre_distance": "count += tl.sum(valid.to(tl.int32), 0)",
            "hits": "count += n_hits",
        }[stage]
        triton += (
            start.replace("def query_contacts(", f"def {stage}(") + tail + "\n    tl.store(COUNTS + source, count)\n\n"
        )
    return load(directory, "warp_counts", source), load(directory, "triton_counts", triton)


@contextmanager
def substitute(method, old, probes, stage):
    warp, triton = probes
    if method == "bvh":
        with (
            patch.object(mesh, "vertex_triangle_collision_detection_kernel", getattr(warp, stage + "_vt")),
            patch.object(mesh, "edge_colliding_edges_detection_kernel", getattr(warp, stage + "_ee")),
        ):
            yield
    elif method == "warp":
        with patch.object(old, "_query_contacts", getattr(warp, stage + "_grid")):
            yield
    else:
        with patch.object(hash_kernels, "query_contacts", getattr(triton, stage)):
            yield


def late_filters(directory, old):
    """Move only the sorted filter lookup below the radius test. Keep row writes and distance math."""
    source = """import warp as wp
from newton._src.geometry.kernels import (
    binary_search, triangle_closest_point, vertex_adjacent_to_triangle, VERTEX_COLLISION_BUFFER_OVERFLOW_INDEX,
    TRI_COLLISION_BUFFER_OVERFLOW_INDEX, EDGE_COLLISION_BUFFER_OVERFLOW_INDEX,
)
from legacy_grid import _cell, _cell_width, _distance, _key
wp.set_module_options({"enable_backward": False})

"""
    for name, kernel, start, end, test in (
        (
            "late_vt",
            mesh.vertex_triangle_collision_detection_kernel,
            "if vertex_triangle_filtering_list:",
            "u1 = pos[t1]",
            "if dist < max_query_radius:",
        ),
        (
            "late_ee",
            mesh.edge_colliding_edges_detection_kernel,
            "if edge_filtering_list:",
            "e1_v0_pos = pos[e1_v0]",
            "if dist < max_query_radius:",
        ),
        ("late_grid", old._query_contacts, "if filters:", "distance = _distance(", "if distance < radius:"),
    ):
        text = inspect.getsource(kernel.func)
        first = text.rindex("\n", 0, len(prefix(text, start))) + 1
        last = text.rindex("\n", 0, len(prefix(text, end))) + 1
        block = "".join("    " + s for s in text[first:last].splitlines(keepends=True))
        moved = (text[:first] + text[last:]).replace(test + "\n", test + "\n" + block)
        source += moved.replace("def " + kernel.func.__name__ + "(", "def " + name + "(") + "\n"
    return load(directory, "late_filters", source)


@contextmanager
def skip_clear(info):
    fill = type(info.edge_colliding_edges).fill_
    skip = {info.vertex_colliding_triangles.ptr, info.edge_colliding_edges.ptr}

    def preserve_rows(array, value):
        if array.ptr not in skip:
            return fill(array, value)
        assert value == -1
        return None

    with patch.object(type(info.edge_colliding_edges), "fill_", preserve_rows):
        yield


@contextmanager
def no_topology(solver, method):
    """Leave shared-vertex tests in place and bypass only the additional lookup lists."""
    if method == "bvh":
        obj = solver.trimesh_collision_detector
        with patch.object(obj, "vertex_triangle_filtering_list", None), patch.object(obj, "edge_filtering_list", None):
            yield
    elif method == "warp":
        grid = solver._grid_detector
        with patch.object(grid, "vertex_filters", (None, None)), patch.object(grid, "edge_filters", (None, None)):
            yield
    else:
        vt, ee = solver._grid_detector.queries
        with patch.object(vt, "filters", None), patch.object(ee, "filters", None):
            yield


@contextmanager
def block_size(old, size):
    """Change only the legacy row kernels. Each thread still owns one source."""
    launch = old.wp.launch

    def adjusted(kernel, *args, **kwargs):
        if kernel is old._query_contacts:
            kwargs["block_dim"] = size
        return launch(kernel, *args, **kwargs)

    with patch.object(old.wp, "launch", adjusted):
        yield
