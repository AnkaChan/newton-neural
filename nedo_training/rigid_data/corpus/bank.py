# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Store one compact state per window. Regenerate native solver inputs only for the resident model."""

import hashlib
import io
import json
import random
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..core import LENGTH, Window
from . import interaction
from .scenes import BUILDERS, Scene, profiles


def split(seed):
    return {18: "validation", 19: "test"}.get(seed % 20, "train")


def record(scene, pre, learn, rng):
    import mujoco as mj

    xml = scene.xml()
    model = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(model)
    for joint, v in scene.velocity.items():
        d.joint(joint).qvel[:] = v
    # Hold the command over a complete training window, including on the maximal rollout.
    starts, states, changes, contacts = [], [], [], []
    for begin, duration in ((0, pre), (pre, learn)):
        for step in range(begin, begin + duration, LENGTH):
            count = min(LENGTH, begin + duration - step)
            d.ctrl[:] = [f(step * scene.dt) for f in scene.commands]
            if step < pre or count < LENGTH:
                mj.mj_step(model, d, nstep=count)
                continue
            starts.append(step)
            states.append(np.concatenate((d.qpos, d.qvel, d.qacc_warmstart, d.ctrl)))
            before = d.qvel.copy()
            peak = 0
            for _ in range(LENGTH):
                mj.mj_step(model, d)
                peak = max(peak, d.ncon)
            changes.append(np.linalg.norm(d.qvel - before))
            contacts.append(peak)
    if np.any(d.warning.number) or not np.isfinite(d.qpos).all() or not np.isfinite(changes).all():
        raise ValueError(f"Unstable rollout {scene.name}")
    # Reserve a quarter for large velocity changes. Sample other phases without replacement.
    n = scene.profile.windows
    if len(starts) < n or not any(contacts):
        raise ValueError(f"Insufficient training time or no contacts for {scene.name}")
    top = sorted(range(len(starts)), key=lambda i: changes[i], reverse=True)
    keep = {max(top, key=lambda i: contacts[i]), *top[: n // 4]}
    keep.update(rng.sample([i for i in top if i not in keep], n - len(keep)))
    ids = sorted(keep)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, xml=xml, states=np.asarray(states)[ids])
    return [starts[i] for i in ids], [contacts[i] for i in ids], buffer.getvalue()


def _path(root, name):
    if name not in BUILDERS and name not in interaction.FAMILIES:
        raise ValueError(name)
    return Path(root) / "corpus" / (name + ".sqlite")


def generate(root, name, start, count, pi=None):
    """Append deterministic layout IDs. Repeating a completed range leaves existing data intact."""
    import mujoco as mj

    profile = profiles()[name]
    if name in interaction.FAMILIES and pi is None:
        raise ValueError(f"{name} needs a PI-1000 cache")
    rows = interaction.runs(Path(pi), name) if name in interaction.FAMILIES else None
    if start < 0 or count <= 0 or (rows is not None and start + count > len(rows)):
        raise ValueError((name, start, count))
    path = _path(root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    config = json.dumps(
        {
            "version": 1,
            "profile": asdict(profile),
            "mujoco": mj.__version__,
            "sources": None if rows is None else [r["usda_sha256"] for r in rows],
        },
        sort_keys=True,
    )
    with closing(sqlite3.connect(path, timeout=60)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, recipe TEXT)")
        db.execute("""CREATE TABLE IF NOT EXISTS episodes (
          seed INTEGER PRIMARY KEY, dt REAL, pre INTEGER, learn INTEGER, starts TEXT, contacts TEXT,
          source TEXT, sha TEXT, payload BLOB)""")
        db.execute("INSERT OR IGNORE INTO config VALUES (1,?)", (config,))
        db.commit()
        if db.execute("SELECT recipe FROM config").fetchone()[0] != config:
            raise ValueError(f"Recipe mismatch at {path}. Use a fresh output directory.")
        for seed in range(start, start + count):
            if db.execute("SELECT 1 FROM episodes WHERE seed=?", (seed,)).fetchone():
                continue
            scene = Scene(name, profile, random.Random(f"{name}/{seed}/model"))
            if rows is None:
                BUILDERS[name](scene)
            else:
                interaction.populate(scene, Path(pi), rows[seed])
            pre, learn = profile.timing.sample(random.Random(f"{name}/{seed}/time"), scene.dt)
            try:
                starts, contacts, payload = record(scene, pre, learn, random.Random(f"{name}/{seed}/windows"))
            except ValueError as exc:
                raise ValueError(f"{name}/{seed}") from exc
            with db:
                db.execute(
                    "INSERT OR IGNORE INTO episodes VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        seed,
                        scene.dt,
                        pre,
                        learn,
                        json.dumps(starts),
                        json.dumps(contacts),
                        rows[seed]["run"] if rows else name,
                        hashlib.sha256(payload).hexdigest(),
                        payload,
                    ),
                )


def windows(root, *, names=None, shard=0, shards=1, first_train_only=False):
    """Stream a bounded partition of the index. Keep whole models together across workers."""
    if not 0 <= shard < shards:
        raise ValueError((shard, shards))
    if names is None:
        names = sorted(p.stem for p in (Path(root) / "corpus").glob("*.sqlite"))
    for name in names:
        with closing(sqlite3.connect(_path(root, name).resolve().as_uri() + "?mode=ro", uri=True)) as db:
            # Partition full split cycles so no worker sees only validation or test.
            sql = "SELECT seed,dt,starts FROM episodes WHERE (seed / 20) % ? = ?"
            sql += " AND seed % 20 < 18 ORDER BY seed LIMIT 1" if first_train_only else " ORDER BY seed"
            for seed, dt, starts in db.execute(sql, (shards, shard)):
                for index, step in enumerate(json.loads(starts)):
                    yield Window("corpus", name, seed, split(seed), index, step, dt)


def read(root, first):
    import mujoco as mj

    path = _path(root, first.task)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        recipe = json.loads(db.execute("SELECT recipe FROM config").fetchone()[0])
        if recipe["version"] != 1 or recipe["mujoco"] != mj.__version__:
            raise ValueError(f"Unsupported recording or MuJoCo version at {path}")
        row = db.execute("SELECT dt,starts,sha,payload FROM episodes WHERE seed=?", (first.episode,)).fetchone()
    if row is None:
        raise KeyError(first.key)
    dt, starts, sha, payload = row
    if hashlib.sha256(payload).hexdigest() != sha or dt != first.dt or split(first.episode) != first.split:
        raise ValueError(first.key)
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        xml = str(data["xml"])
        model = mj.MjModel.from_xml_string(xml)
        states = data["states"]
        starts = json.loads(starts)
        if model.opt.timestep != dt or states.shape != (len(starts), model.nq + 2 * model.nv + model.nu):
            raise ValueError(f"Inconsistent state layout at {first.key}")
        return xml, model, states, starts
