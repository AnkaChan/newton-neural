# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Index source assets, native episodes and replay-only tracks. Require complete checks for both consumers."""

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from harp.fetch import REV, inventory
from harp.references import decode
from harp.scene_io import COUNTS, Episode, package


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_csv(out, name, rows):
    with (out / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def catalog(root):
    out = root / "review"
    out.mkdir(exist_ok=True)
    for name in ["index.html", "player.js"]:
        path = Path(__file__).with_name(name)
        if path.exists():
            shutil.copyfile(path, out / name)
    blobs = [{"path": x["path"], "bytes": x["size"], "git_blob": x["sha"]} for x in inventory(root)]
    members = []
    for group in ("surface", "fmb9", "furn4"):
        xml, files = package(root, group)
        pack = "scene" + ("" if group == "surface" else "_" + group) + ".pack.gz"
        for name, data in {"scene.xml": xml.encode(), **files}.items():
            member = root / "models" / pack / name
            member.parent.mkdir(exist_ok=True, parents=True)
            member.write_bytes(data)
            members.append({"pack": pack, "path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    tracks = decode(root)
    rows = []
    windows = []
    manifest = {}
    primitives = json.loads((root / "upstream/live/sim/assets/primitives.json").read_bytes())
    for name, count in COUNTS.items():
        for i in range(count):
            ep = Episode(root, name, i)
            group = name if name in ("fmb9", "furn4") else "reposing"
            shape = primitives[i]["type"] if group == "reposing" else group
            split = "train" if i % 10 < 8 else ("validation" if i % 10 == 8 else "test")
            key = f"{name}/{i}"
            checks = json.loads((root / f"checks/{key}.json").read_bytes())
            pair = json.loads((root / f"consumers/{key}.json").read_bytes())
            g2 = json.loads((root / f"g2/{key}.json").read_bytes())
            if g2["windows"] != pair["windows"] or not np.isfinite(g2["max_abs_step"]):
                raise ValueError(key)
            if not (
                len(ep.times) == len(ep.frames) == 12 * pair["windows"]
                and ep.spec["maxDelta"] == checks["max_acceleration_delta"]
                and max(checks["errors"]) < 1e-7
                and np.all(np.array(pair["fk"]) <= [3e-6, 3e-6, 2e-4])
            ):
                raise ValueError(key)
            s = ep.cfg["summary"]
            kp = np.asarray(ep.cfg["model"]["actuator_gainprm"]).reshape(29, -1)[:, 0]
            kd = -np.asarray(ep.cfg["model"]["actuator_biasprm"]).reshape(29, -1)[:, 2]
            torque = (
                kp * (ep.raw["ctrl"][ep.times] - ep.raw["qpos"][ep.times, :29]) - kd * ep.raw["qvel"][ep.times, :29]
            )
            clipped = abs(torque - ep.stack("qfrc_actuator")[:, :29]).max(1) > 1.0e-9
            for start in range(0, len(ep.frames), 12):
                times = ep.times[start : start + 12]
                distances = [
                    ep.field(k, "contacts").reshape(-1, 22)[:, 4].min(initial=0.0) for k in range(start, start + 12)
                ]
                windows.append(
                    {
                        "key": key,
                        "split": split,
                        "window": start // 12,
                        "packed_start": start,
                        "raw_start": times[0],
                        "saturated_steps": int(clipped[start : start + 12].sum()),
                        "board_velocity_reset_steps": int((ep.raw["phase"][times, 4] == 0).sum())
                        if name == "furn4"
                        else 0,
                        "native_depth_mm": -1000 * min(distances),
                        "max_contacts": int(ep.raw["counts"][times, 0].max()),
                    }
                )
            rows.append(
                {
                    "key": key,
                    "shape": shape,
                    "policy": ep.cfg["policy"],
                    "seed": s["seed"],
                    "split": split,
                    "nv": ep.nv,
                    "steps": len(ep.raw["phase"]),
                    "seconds": round(len(ep.raw["phase"]) * ep.cfg["dt"], 4),
                    "windows": pair["windows"],
                    "end": s["end"],
                    "goals": s.get("goals"),
                    "success": s.get("fullSuccess"),
                    "seated": s.get("legsSeatedAtEnd", s.get("seated")),
                    "native_acc_delta": ep.spec["maxDelta"],
                    "reduced_error": max(checks["errors"]),
                    "fk_position": pair["fk"][0],
                    "fk_quat": pair["fk"][1],
                    "fk_twist": pair["fk"][2],
                    "inertia_change": pair["inertia_change"],
                    "runtime_inertia_change": pair["runtime_inertia_change"],
                    "saturated_steps": int(clipped.sum()),
                    "newton_depth_mm": pair["peak_depth_mm"],
                    "native_depth_mm": max(w["native_depth_mm"] for w in windows[-pair["windows"] :]),
                    "board_intervention": name == "furn4",
                }
            )
            for folder in ("records", "assembly", "checks", "consumers", "g2"):
                for suffix in ["json", "bin"] if folder in ("records", "assembly") else ["json"]:
                    path = f"{folder}/{key}.{suffix}"
                    manifest[path] = digest(root / path)
    for name, items in [
        ("assets", blobs),
        ("members", members),
        ("tracks", tracks),
        ("episodes", rows),
        ("windows", windows),
    ]:
        write_csv(out, name, items)
    report = {"revision": REV, "episodes": rows, "tracks": tracks, "assets": blobs, "members": members}
    (out / "catalog.json").write_text(json.dumps(report, indent=2) + "\n")
    for f in [
        *(out.glob("*.csv")),
        out / "catalog.json",
        *(root.glob("reference/*.npz")),
        *(f for f in root.glob("models/**/*") if f.is_file()),
    ]:
        manifest[str(f.relative_to(root))] = digest(f)
    (out / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in sorted(manifest.items())))
    print("Tracks", len(tracks), Counter(t["task"] for t in tracks))
    print("Blobs", len(blobs), "pack entries", len(members), "unique", len({x["sha256"] for x in members}))
    print(
        len(windows),
        "windows",
        len(windows) * 12,
        "steps",
        sum(x["steps"] for x in rows),
        "raw",
        Counter(r["split"] for r in rows),
    )
    for k in [
        "native_acc_delta",
        "reduced_error",
        "fk_position",
        "fk_quat",
        "fk_twist",
        "inertia_change",
        "native_depth_mm",
        "newton_depth_mm",
    ]:
        r = max(rows, key=lambda x: x[k])
        print(k, r[k], r["key"])
    for name in COUNTS:
        attempts = [r for r in rows if r["key"].startswith(name)]
        print(
            name,
            len(attempts),
            Counter(r["end"] for r in attempts),
            sum(bool(r["goals"]) for r in attempts),
            sum(bool(r["success"]) for r in attempts),
            sum(bool(r["success"]) and r["seated"] == 4 for r in attempts),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    catalog(parser.parse_args().base)
