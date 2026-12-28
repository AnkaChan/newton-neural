// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0

// Reassemble each saved state in the matching published MuJoCo WASM build.
import loadMujoco from "./vendor/mujoco/mujoco.js";
import { loadScenePack, loadModel } from "./js/pack.js";
const { name, ids } = Object.fromEntries(new URL(import.meta.url).searchParams);
async function run() {
  const mj = await loadMujoco();
  const suffix = ["surface", "shared"].includes(name) ? "" : "_" + name;
  const model = loadModel(
    mj,
    await loadScenePack("assets/scene" + suffix + ".pack.gz"),
  );
  const d = new mj.MjData(model);
  for (const id of ids.split(",")) {
    const url = "/read/" + name + "/" + id;
    const cfg = await (await fetch(url + ".json")).json();
    const raw = new Float64Array(
      await (await fetch(url + ".bin")).arrayBuffer(),
    );
    let stride = 0,
      spans = {};
    for (const [key, n] of cfg.fields) {
      spans[key] = [stride, n];
      stride += n;
    }
    mj.mj_resetData(model, d);
    model.opt.timestep = cfg.dt;
    for (const [key, v] of Object.entries(cfg.model)) model[key].set(v);
    mj.mj_setConst(model, d);
    function frame(t) {
      const read = (k) =>
        raw.subarray(
          t * stride + spans[k][0],
          t * stride + spans[k][0] + spans[k][1],
        );
      mj.mj_resetData(model, d);
      d.time = read("phase")[5];
      for (const [k, v] of Object.entries({
        qpos: "qpos",
        qvel: "qvel",
        ctrl: "ctrl",
        qacc_warmstart: "warm",
        qfrc_applied: "applied",
        mocap_pos: "mocap_pos",
        mocap_quat: "mocap_quat",
      }))
        d[k].set(read(v));
      mj.mj_forward(model, d);
      return read;
    }
    const size = raw.length / stride;
    const windows = Math.min(12, Math.floor(size / 12));
    if (!windows) throw Error("episode shorter than one window");
    const chunks = [],
      layout = [],
      times = [];
    let bytes = 0;
    let maxDelta = 0;
    for (let w = 0; w < windows; w++) {
      // Stratify by time. Alternate midpoint and the largest change in active row count.
      const lo = Math.floor((size * w) / windows),
        hi = Math.floor((size * (w + 1)) / windows);
      let at = Math.floor((lo + hi - 12) / 2);
      if (w % 2) {
        let peak = 0;
        for (let j = lo + 1; j < hi; j++) {
          const c = j * stride + spans.counts[0] + 1;
          const change = Math.abs(raw[c] - raw[c - stride]);
          if (change > peak) {
            peak = change;
            at = Math.max(lo, Math.min(j - 6, hi - 12));
          }
        }
      }
      for (let i = at; i < at + 12; i++) {
        const read = frame(i);
        if (d.ncon !== read("counts")[0] || d.nefc !== read("counts")[1])
          throw Error("constraint count mismatch " + i);
        for (let j = 0; j < model.nv; j++)
          maxDelta = Math.max(maxDelta, Math.abs(d.qacc[j] - read("qacc")[j]));
        if (!Number.isFinite(maxDelta) || maxDelta > 1e-8)
          throw Error("acceleration mismatch " + maxDelta + " at " + i);
        const sparse = model.nv > 60;
        const frameData = {};
        const save = (k, v) => {
          // Copy WASM views now. The next forward pass reuses the same storage.
          let a = Float64Array.from(v);
          chunks.push(a);
          frameData[k] = [bytes / 8, a.length];
          bytes += a.byteLength;
        };
        for (let k of [
          "M",
          "qfrc_smooth",
          "qfrc_actuator",
          "qacc_smooth",
          "xpos",
          "xquat",
          "xipos",
          "cvel",
          "subtree_com",
          "efc_D",
          "efc_aref",
          "efc_type",
          "efc_id",
          "efc_frictionloss",
          "efc_force",
          "efc_J",
          "qfrc_constraint",
        ])
          save(k, d[k]);
        if (sparse)
          for (let k of ["efc_J_colind", "efc_J_rowadr", "efc_J_rownnz"])
            save(k, d[k]);
        const contacts = d.contact,
          cone = [];
        for (let k = 0; k < d.ncon; k++) {
          const c = contacts.get(k);
          cone.push(
            c.efc_address,
            c.dim,
            c.geom1,
            c.geom2,
            c.dist,
            ...c.friction,
            ...c.pos,
            ...c.frame,
          );
          c.delete();
        }
        contacts.delete();
        save("contacts", cone);
        // Independent native row-force reference at zero acceleration, on identical contacts.
        const residual = Float64Array.from(d.efc_aref, (v) => -v);
        mj.mj_constraintUpdate(model, d, residual, new Float64Array(1), 0);
        save("force_zero", d.efc_force);
        layout.push({ i, ne: d.ne, nf: d.nf, n: d.nefc, data: frameData });
        times.push(i);
      }
    }
    const header = {
      name,
      id: Number(id),
      times,
      layout,
      maxDelta,
      impratio: model.opt.impratio,
      massCol: Array.from(model.M_colind),
      massNnz: Array.from(model.M_rownnz),
      massAdr: Array.from(model.M_rowadr),
      root: Array.from(model.body_rootid),
      sparse: model.nv > 60,
      version: mj.mj_version(),
    };
    const out = "/save/" + name + "/" + id;
    for (const [suffix, body] of [
      [".bin", new Blob(chunks)],
      [".json", JSON.stringify(header)],
    ]) {
      const r = await fetch(out + suffix, { method: "POST", body });
      if (!r.ok) throw Error("write failed");
    }
    postMessage({
      type: "saved",
      name,
      id,
      frames: layout.length,
      bytes,
      maxDelta,
    });
  }
  postMessage({ type: "finished" });
}
run().catch((e) =>
  postMessage({ type: "error", message: String(e) + " " + e.stack }),
);
