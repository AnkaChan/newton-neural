# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Map HARP browser inputs and captured native rows into solver batches."""

import csv
import gzip
import json
import struct
from functools import lru_cache

import numpy as np

COUNTS = {"surface": 57, "shared": 57, "fmb9": 32, "furn4": 64}


@lru_cache(maxsize=3)
def unpack(path):
    data = gzip.decompress(path.read_bytes())
    at = 4 + struct.unpack_from("<I", data)[0]
    header = json.loads(data[4:at])
    files = {}
    for name, size in header["files"]:
        if "/" in name or ".." in name:
            raise ValueError(name)
        files["meshes/" + name] = data[at : at + size]
        at += size
    if at != len(data) or len(files) != len(header["files"]):
        raise ValueError(path)
    return header["xml"], files


def package(root, name):
    suffix = "_" + name if name in ("fmb9", "furn4") else ""
    return unpack(root / "upstream/live/sim/assets" / f"scene{suffix}.pack.gz")


def episode(root, name, index, folder="records"):
    base = root / folder / name / str(index)
    cfg = json.loads(base.with_suffix(".json").read_bytes())
    assert cfg["id"] == index and cfg["name"] == name
    data = np.memmap(base.with_suffix(".bin"), mode="r", dtype="<f8").reshape(4 * cfg["summary"]["steps"], -1)
    start = 0
    fields = {}
    for key, width in cfg["fields"]:
        fields[key] = data[:, start : start + width]
        start += width
    if start != data.shape[1] or not np.isfinite(data).all():
        raise ValueError(base)
    return cfg, fields


def restore_model(root, cfg):
    import mujoco as mj

    xml, mesh = package(root, cfg["name"])
    m = mj.MjModel.from_xml_string(xml, mesh)
    assert m.nq == cfg["nq"] and m.nv == cfg["nv"] and m.nu == 29 and m.na == 0
    assert m.opt.cone == mj.mjtCone.mjCONE_ELLIPTIC
    m.opt.timestep = cfg["dt"]
    for key, values in cfg["model"].items():
        target = getattr(m, key)
        target[:] = np.asarray(values).reshape(target.shape)
    mj.mj_setConst(m, mj.MjData(m))
    return m


class Episode:
    """Map one demonstration and its time-aligned, non-overlapping native windows."""

    def __init__(self, root, name, index):
        self.root = root
        self.cfg, self.raw = episode(root, name, index)
        base = root / "assembly" / name / str(index)
        self.spec = json.loads(base.with_suffix(".json").read_bytes())
        self.rows = np.memmap(base.with_suffix(".bin"), mode="r", dtype="<f8")
        self.frames = self.spec["layout"]
        self.times = np.asarray(self.spec["times"])
        assert self.spec["version"] == self.cfg["version"] and self.spec["name"] == name and self.spec["id"] == index
        assert np.all(np.diff(self.times.reshape(-1, 12), axis=1) == 1) and np.all(np.diff(self.times) > 0)
        assert self.spec["maxDelta"] <= 1.0e-8 and np.isfinite(self.rows).all()
        assert max(i + n for i, n in self.frames[-1]["data"].values()) == len(self.rows)
        self.nv = self.cfg["nv"]

    def field(self, k, key):
        p, n = self.frames[k]["data"][key]
        return self.rows[p : p + n]

    def stack(self, key):
        return np.stack([self.field(i, key) for i in range(len(self.frames))])

    def jacobian(self, k):
        f = self.frames[k]
        values = self.field(k, "efc_J")
        if not self.spec["sparse"]:
            return values.reshape(f["n"], self.nv)
        nnz = self.field(k, "efc_J_rownnz").astype(int)
        dst = np.repeat(np.arange(f["n"]), nnz)
        adr = self.field(k, "efc_J_rowadr").astype(int)
        idx = np.arange(len(dst)) + (adr - (nnz.cumsum() - nnz))[dst]
        col = self.field(k, "efc_J_colind").astype(int)[idx]
        result = np.zeros((f["n"], self.nv))
        result[dst, col] = values[idx]
        return result

    def mass(self, k):
        counts = np.array(self.spec["massNnz"])
        dst = np.repeat(np.arange(self.nv), counts)
        idx = np.arange(len(dst)) + (np.array(self.spec["massAdr"]) - (counts.cumsum() - counts))[dst]
        col = np.array(self.spec["massCol"])[idx]
        mat = np.zeros((self.nv, self.nv))
        mat[dst, col] = self.field(k, "M")[idx]
        mat[col, dst] = mat[dst, col]
        return mat


def paired_windows(root, split, *, families=tuple(COUNTS)):
    """Yield each episode and its aligned window starts without mixing policies or dropping failures."""
    if split not in ("train", "validation", "test") or not families or not set(families) <= COUNTS.keys():
        raise ValueError((split, families))
    with (root / "review/episodes.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            name, idx = record["key"].split("/")
            if record["split"] != split or name not in families:
                continue
            ep = Episode(root, name, int(idx))
            starts = np.arange(0, len(ep.frames), 12)
            if len(starts) != int(record["windows"]):
                raise ValueError(record["key"])
            yield ep, starts
