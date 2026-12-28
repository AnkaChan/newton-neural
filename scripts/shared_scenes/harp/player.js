// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0

import loadMujoco from "../upstream/live/sim/vendor/mujoco/mujoco.js";
import { loadScenePack, loadModel } from "../upstream/live/sim/js/pack.js";
import { createView } from "../upstream/live/sim/js/render.js";
const el = (id) => document.getElementById(id);
function link(parent, label, href) {
  const a = document.createElement("a");
  a.textContent = label;
  a.href = href;
  parent.appendChild(a);
  return a;
}
async function load(url, format = "json") {
  const response = await fetch(url);
  if (!response.ok) throw Error(url + " " + response.status);
  return response[format]();
}
async function main() {
  const catalog = await load("catalog.json");
  const key = new URLSearchParams(location.search).get("episode") || "fmb9/0";
  const row = catalog.episodes.find((item) => item.key === key);
  if (!row) throw Error("Unknown episode");
  const [name, id] = key.split("/");
  function list() {
    const group = el("group").value;
    const container = el("items");
    container.replaceChildren();
    for (const item of catalog[group]) {
      let label, href;
      if (group === "episodes") {
        const detail =
          item.goals != null
            ? item.goals + " goals"
            : item.seated + " seated at end";
        label = [item.key, item.shape, item.end, detail].join(" · ");
        href = "?episode=" + item.key;
      } else if (group === "tracks") {
        label =
          item.task + " · " + item.source + " · " + item.frames + " frames";
        href = "../" + item.file;
      } else {
        label = (item.pack ? item.pack + " · " : "") + item.path;
        href = item.pack
          ? "../models/" + item.pack + "/" + item.path
          : "../upstream/" + item.path;
      }
      if (!label.toLowerCase().includes(el("filter").value.toLowerCase()))
        continue;
      const a = link(container, label, href);
      if (item.key === key) a.setAttribute("aria-current", "page");
    }
    el("count").textContent = container.childElementCount;
  }
  el("group").onchange = list;
  el("filter").oninput = list;
  list();
  el("heading").textContent =
    key + " · " + row.shape + " · " + row.nv + " DOFs";
  el("status").textContent =
    row.end +
    (row.seated != null
      ? " · " + row.seated + " seated at end"
      : " · " + row.goals + " goals reached") +
    (row.board_intervention
      ? " · Board motion is constrained by the demo script outside the flip."
      : "");
  el("info").textContent =
    row.policy +
    " · Seed " +
    row.seed +
    " · " +
    row.split +
    " · " +
    row.steps +
    " substeps · " +
    row.windows +
    " windows";
  const path = "../records/" + key;
  for (const [label, url] of [
    ["Metadata", path + ".json"],
    ["Raw states", path + ".bin"],
    ["Native rows", "../assembly/" + key + ".json"],
    ["Binary rows", "../assembly/" + key + ".bin"],
  ])
    link(el("links"), label, url);
  const live = "../upstream/live/";
  const parts = ["fmb9", "furn4"].includes(name);
  const packUrl =
    live + "sim/assets/scene" + (parts ? "_" + name : "") + ".pack.gz";
  const [cfg, raw, mj, pack] = await Promise.all([
    load(path + ".json"),
    load(path + ".bin", "arrayBuffer"),
    loadMujoco(),
    loadScenePack(packUrl),
  ]);
  el("details").textContent = JSON.stringify(cfg.summary, null, 2);
  const model = loadModel(mj, pack);
  for (const [k, v] of Object.entries(cfg.model)) model[k].set(v);
  const data = new mj.MjData(model);
  const view = createView(el("stage"), model, mj, { shadowSize: 1024 });
  await view.loadRobot(live);
  if (parts) {
    const pegs = name === "fmb9",
      asset = pegs ? "pegs" : "assembly";
    const colors = pegs
      ? [
          "#ff6041",
          "#ffb12b",
          "#28c4ae",
          "#fd7c2d",
          "#ee5080",
          "#8b85fa",
          "#17b6db",
          "#ffd247",
          "#a1cf41",
        ]
      : Array(4).fill("#ff8142");
    await view.loadParts(live + "data/", [
      { body: "board", mesh: asset + "-board", color: "#3370a4" },
      ...colors.map((color, i) => ({
        body: (pegs ? "peg" : "leg") + i,
        mesh: asset + "-part" + i,
        color,
      })),
    ]);
    view.camera.position.set(1.55, -0.89, 0.94);
    view.controls.target.set(0.55, -0.05, 0.3);
  }
  function visibility() {
    view.showCollision(el("collision").checked);
    if (!parts)
      for (let i = 0; i < 57; i++)
        for (const p of ["object_", "goal_"]) {
          const g = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM.value, p + i);
          view.geomMesh(g).visible = i === Number(id);
        }
  }
  el("collision").onchange = visibility;
  visibility();
  const values = new Float64Array(raw),
    offsets = {};
  let stride = 0;
  for (const [k, n] of cfg.fields) {
    offsets[k] = stride;
    stride += n;
  }
  const seek = el("seek"),
    play = el("play");
  seek.max = values.length / stride - 1;
  let t = 0,
    last = 0,
    playing = false,
    previous = -1;
  function toggle(on) {
    playing = on;
    play.textContent = on ? "Pause" : "Play";
  }
  play.onclick = () => {
    if (t >= Number(seek.max)) t = 0;
    toggle(!playing);
  };
  seek.oninput = () => {
    t = Number(seek.value);
    toggle(false);
  };
  play.disabled = false;
  view.renderer.setAnimationLoop((now) => {
    if (playing)
      t +=
        (Math.min(100, now - last) * 0.001 * Number(el("rate").value)) / cfg.dt;
    last = now;
    if (t >= Number(seek.max)) {
      t = Number(seek.max);
      toggle(false);
    }
    const i = Math.floor(t);
    if (i !== previous) {
      for (const k of ["qpos", "mocap_pos", "mocap_quat"]) {
        const offset = i * stride + offsets[k];
        data[k].set(values.subarray(offset, offset + data[k].length));
      }
      mj.mj_fwdPosition(model, data);
      view.update(data.geom_xpos, data.geom_xmat, data.xpos, data.xquat);
      previous = i;
      seek.value = i;
      el("clock").textContent =
        (i * cfg.dt).toFixed(3) +
        " s · " +
        i +
        " / " +
        seek.max +
        " · " +
        values[i * stride + offsets.counts] +
        " contacts";
    }
    view.render();
  });
}
main().catch((error) => {
  el("status").textContent = error.message;
  console.error(error);
});
