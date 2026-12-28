# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Decode published motion tracks without treating them as physics training labels."""

import gzip
import json
import struct

import numpy as np


def decode(base):
    src = base / "upstream"
    out = base / "reference"
    out.mkdir(exist_ok=True)
    records = []

    def module(path, prefix="default "):
        text = (src / "media" / f"{path}.mjs").read_text()
        return json.JSONDecoder().raw_decode(text.split("export " + prefix, 1)[1].strip())[0]

    def data(path):
        raw = (src / path.split("?")[0]).read_bytes()
        if raw.startswith(bytes.fromhex("1f8b")):
            raw = gzip.decompress(raw)
        return raw

    def add(task, source, path, hz, frames, width, kind, raw=None, offset=0, **extra):
        if raw is None:
            raw = data(path)
            if len(raw) != frames * width * 4:
                raise ValueError((path, frames, width, len(raw)))
        values = np.frombuffer(raw, "<f4", count=frames * width, offset=offset).reshape(frames, width)
        if not np.isfinite(values).all():
            raise ValueError(source)
        name = f"{len(records):03d}-{task}.npz"
        np.savez(out / name, samples=values, **extra)
        records.append(
            {
                "task": task,
                "source": source,
                "path": path.split("?")[0],
                "hz": hz,
                "frames": frames,
                "width": width,
                "layout": kind,
                "file": "reference/" + name,
            }
        )
        return values

    meta = json.loads((src / "media/carry-usd.json").read_bytes())
    direct = (meta["tracks"] + 1) * 7
    path = "media/carry-usd.bin"
    add("carry", "carry", path, meta["hz"], meta["keys"][-1] + 1, meta["tracks"] * 7, "link poses", data(path))
    folder = "media/longhorizon-3d/"
    model = json.loads((src / folder / "model.json").read_bytes())
    long = module("longhorizon-3d/recordings")
    hammer = module("longhorizon-3d/hammer")
    long[hammer["src"]] = hammer
    for url, spec in long.items():
        task = spec["task"]
        parts = spec["shapes"] if "shapes" in spec else model[task]
        add(
            task,
            url,
            folder + spec["file"],
            60,
            spec["ticks"],
            29 + 7 * len({p["name"] for p in parts} - {"table"}),
            "29 joints + part poses",
        )
    clips = module("reposing-3d/clips", "const clips = ")
    for url, spec in module("reposing-3d/recordings", "const recordings = ").items():
        dims = direct if spec.get("direct") else 29 + 7 * (2 + len(spec["blocks"]))
        add(
            "reposing",
            url,
            spec["path"],
            30,
            round(clips[url]["duration"] * 30),
            dims,
            "link poses" if spec.get("direct") else "29 joints + object, goal and block poses",
        )
    for url, spec in module("plate-3d/clips", "const clips = ").items():
        add("plate", url, spec["poses"], 60, round(spec["duration"] * 60), direct, "link poses")
    path = "media/tabletop-3d/scene.bin"
    raw = data(path)
    offset = 0
    for url, spec in module("tabletop-3d/index", "const clips = ").items():
        offset += add("tabletop", url, path, 60, round(spec["duration"] * 60), direct, "link poses", raw, offset).nbytes
    for p in module("tabletop-3d/index", "const props = "):
        offset += 4 * (8 * p["vertices"] + p["indices"])
    if offset != len(raw):
        raise ValueError(path)
    path = "media/films/twin.bin.gz"
    films = module("films/index")
    raw = data(path)
    offset = 4 + struct.unpack_from("<I", raw)[0]
    header = json.loads(raw[4:offset])
    for _, _, _, v, n, *_ in header["meshes"]:
        offset += v * 12 + 4 * ((n + 1) // 2)
    for key, spec in header["runs"].items():
        if spec["frames"] != films["runs"][key]["frames"]:
            raise ValueError(key)
        offset += add(
            spec["task"], key, path, films["fps"], spec["frames"], len(spec["links"]) * 7, "link poses", raw, offset
        ).nbytes
    if offset != len(raw):
        raise ValueError(path)
    paired = json.loads((src / "media/work/pairs.json").read_bytes())
    for item in paired["pairs"]:
        path = "media/work/" + item["file"]
        raw = data(path)
        offset = 36 * 4
        for pol, spec in zip(paired["policies"], item["trials"], strict=True):
            values = add(
                "pingpong",
                f"{pol['name']} {item['id']}",
                path,
                paired["hz"],
                spec["ticks"],
                94,
                "29 joints + object pose + 29 velocities + 29 measured torques",
                raw,
                offset,
                reset=np.frombuffer(raw, "<f4", count=36),
            )
            work = abs(values[:, 36:65].astype("d") * values[:, 65:]).sum(0) / paired["hz"]
            np.testing.assert_allclose([work[:7].sum(), work[7:].sum()], spec["joules"], rtol=0, atol=1e-7)
            offset += values.nbytes
        if offset != len(raw):
            raise ValueError(path)
    return records
