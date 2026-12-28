# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compile one source of truth for native replay, maximal body maps, and visual inspection."""

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import newton
import numpy as np
import warp as wp
from scene import KD, KP, TASKS, H, assemble, build, source


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_scene(folder, task):
    import mujoco as mj

    folder.mkdir(parents=True, exist_ok=False)
    _b, _n, s = assemble(task, str(folder / "topology.xml"))
    m = s.mj_model
    mj.mj_saveModel(m, str(folder / "native.mjb"))
    # Newton exports the XML before the native contact and time settings above.
    # Preserve these settings in the topology used to allocate MJWarp buffers.
    tree = ET.parse(folder / "topology.xml")
    option = tree.find("option")
    option.set("timestep", str(m.opt.timestep))
    for node in tree.iterfind(".//worldbody//geom"):
        geom = m.geom(node.get("name"))
        for key in ("solref", "solimp"):
            node.set(key, " ".join(str(v) for v in getattr(geom, key)))
    tree.write(folder / "topology.xml", encoding="unicode")
    reduced = mj.MjModel.from_xml_path(str(folder / "topology.xml"))
    assert reduced.opt.timestep == m.opt.timestep
    for field in (
        "geom_solref",
        "geom_solimp",
        "M_rownnz",
        "M_colind",
        "M_rowadr",
        "jnt_type",
        "jnt_bodyid",
        "body_rootid",
    ):
        np.testing.assert_array_equal(getattr(m, field), getattr(reduced, field))
    assert m.nu == 9 * task.robots and m.na == 0 and m.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST
    np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(m.nu))
    np.testing.assert_allclose(m.actuator_gainprm[:, 0], np.tile(KP, task.robots))
    np.testing.assert_allclose(-m.actuator_biasprm[:, 2], np.tile(KD, task.robots))
    pairs = [sorted([int(m.eq_obj1id[j]), int(m.eq_obj2id[j])]) for j in np.flatnonzero(m.eq_active0)]
    assert pairs == [[9 * i + 7, 9 * i + 8] for i in range(task.robots)]
    maximal = build(task, True)
    names = maximal.body_label
    ids = [m.body(a.replace("/", "_")).id for a in names]
    np.testing.assert_allclose(m.body_mass[ids], maximal.body_mass, atol=2e-6)
    np.testing.assert_allclose(m.body_ipos[ids], np.asarray(maximal.body_com), atol=2e-6)
    assert len(ids) == m.nbody - 1 - 2 * task.robots
    urdf = source()
    limits = [
        float(j.find("limit").get("velocity")) for j in ET.parse(urdf).findall("joint") if j.get("type") != "fixed"
    ]
    files = [
        urdf,
        *sorted(
            {
                (urdf.parent.parent / x.get("filename").removeprefix("package://franka_emika_panda/")).resolve()
                for x in ET.parse(urdf).iter("mesh")
            }
        ),
    ]
    meta = {
        "task": vars(task),
        "dt": H,
        "model": digest(folder / "native.mjb"),
        "topology": digest(folder / "topology.xml"),
        "assets": {str(x.relative_to(urdf.parent.parent)): digest(x) for x in files},
        "versions": {
            "mujoco": mj.__version__,
            "newton": newton.__version__,
            "warp": wp.__version__,
            "numpy": np.__version__,
        },
        "body_ids": ids,
        "body_names": names,
        "limit": limits,
        "nu": m.nu,
        "nv": m.nv,
        "neq": pairs,
    }
    (folder / "model.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("COMPILED", task.name, m.nv, ids)


if __name__ == "__main__":
    import sys

    for name in sys.argv[2:] or TASKS:
        compile_scene(Path(sys.argv[1]) / name, TASKS[name])
