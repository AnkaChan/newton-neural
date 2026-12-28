// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0

// Instrument each unmodified physics call in the dedicated worker. No control writes.
let record, fields, meta, pos;
function beforeStep(m, d, s) {
  const values = {
    qpos: d.qpos,
    qvel: d.qvel,
    warm: d.qacc_warmstart,
    ctrl: d.ctrl,
    applied: d.qfrc_applied,
    mocap_pos: d.mocap_pos,
    mocap_quat: d.mocap_quat,
    action: s.lastAction,
    phase: [
      s.step,
      s.active ?? s.primitive ?? -1,
      s.goalIndex ?? s.goals ?? -1,
      s.hold === true ? 1 : 0,
      s.flip ? 1 : 0,
      d.time,
    ],
  };
  if (!meta) {
    const model = {};
    for (const key of [
      "body_mass",
      "body_inertia",
      "body_ipos",
      "body_iquat",
      "geom_priority",
      "geom_friction",
      "geom_contype",
      "geom_conaffinity",
      "actuator_gainprm",
      "actuator_biasprm",
      "dof_armature",
      "dof_frictionloss",
    ])
      model[key] = Array.from(m[key]);
    fields = Object.entries(values).map(([k, v]) => [k, v.length]);
    fields.push(["qacc", d.qacc.length], ["counts", 2]);
    meta = {
      fields,
      model,
      dt: m.opt.timestep,
      version: mj.mj_version(),
      nq: m.nq,
      nv: m.nv,
    };
    pos = 0;
    record = new Float64Array(
      4 * limit * fields.reduce((n, [, size]) => n + size, 0),
    );
  }
  for (const a of Object.values(values)) {
    record.set(a, pos);
    pos += a.length;
  }
}
function afterStep(d) {
  record.set(d.qacc, pos);
  pos += d.qacc.length;
  record[pos++] = d.ncon;
  record[pos++] = d.nefc;
}
self.beforeStep = beforeStep;
self.afterStep = afterStep;
const {
  name,
  limit,
  policy: policyId,
} = Object.fromEntries(new URL(import.meta.url).searchParams);
self.DEMO_POLICY = policyId;
async function save(id, summary) {
  let res = await fetch("/save/" + name + "/" + id + ".bin", {
    method: "POST",
    body: record.subarray(0, pos),
  });
  if (!res.ok) throw Error("binary write failed");
  res = await fetch("/save/" + name + "/" + id + ".json", {
    method: "POST",
    body: JSON.stringify({ ...meta, id, name, policy: policyId, summary }),
  });
  if (!res.ok) throw Error("metadata write failed");
  meta = null;
  record = null;
}
async function runJobs() {
  const ids = new URL(import.meta.url).searchParams
    .get("ids")
    .split(",")
    .map(Number);
  const starts = await (
    await fetch(
      "assets/" +
        (name === "fmb9" || name === "furn4"
          ? name + "_starts"
          : "primitives") +
        ".json",
    )
  ).json();
  await boot(true);
  for (const id of ids) {
    const seed = 122800 + id;
    let summary;
    if (name === "furn4") {
      sim.reset(starts[id], seed);
      let end;
      while (sim.state().step < limit && !(end = await sim.step())) {}
      summary = { ...sim.summary(), end: end || "step cap" };
    } else if (name === "fmb9") {
      reset({ state: starts[id], seed });
      while (S.step < limit && !S.ended) await controlStep();
      summary = {
        steps: S.step,
        completed: S.last.completed,
        seated: S.last.seated,
        fullSuccess: S.last.fullSuccess,
        end: S.last.done || "step cap",
        insertSteps: S.insertSteps,
      };
    } else {
      autoReset = false;
      reset({ primitive: id, seed });
      while (S.step < limit && !S.ended) await controlStep();
      summary = { steps: S.step, goals: S.goals, end: S.lastEnd || "step cap" };
    }
    await save(id, { ...summary, seed });
    postMessage({ type: "saved", name, id, summary });
  }
  postMessage({ type: "finished" });
}
runJobs().catch((e) =>
  postMessage({ type: "error", message: String(e) + " " + e.stack }),
);
