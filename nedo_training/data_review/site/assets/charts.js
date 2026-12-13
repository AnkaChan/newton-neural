/* Charts of the training-data review. Plain SVG, no dependency.
   A chart is a <div class="chart" data-spec='{...}'>; the data is read from window.REVIEW by path. */
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const SERIES = ["var(--series-1)", "var(--series-2)", "var(--series-3)"];

  function get(path) {
    return path.split(".").reduce((node, key) => (node == null ? node : node[key]), window.REVIEW);
  }
  function el(name, attrs, parent) {
    const node = document.createElementNS(NS, name);
    for (const key in attrs || {}) node.setAttribute(key, attrs[key]);
    if (parent) parent.appendChild(node);
    return node;
  }
  function text(parent, x, y, content, attrs) {
    const node = el("text", Object.assign({ x, y }, attrs || {}), parent);
    node.textContent = content;
    return node;
  }
  function fmt(value, unit) {
    if (value == null || !isFinite(value)) return "n/a";
    const a = Math.abs(value);
    let s;
    if (a === 0) s = "0";
    else if (a >= 10000) s = (value / 1000).toFixed(a >= 100000 ? 0 : 1) + "K";
    else if (a >= 100) s = value.toFixed(0);
    else if (a >= 10) s = value.toFixed(1);
    else if (a >= 1) s = value.toFixed(2);
    else if (a >= 0.01) s = value.toFixed(3);
    else s = value.toExponential(1);
    return unit ? s + " " + unit : s;
  }
  function trim(label) {
    return /^-?\d+\.\d+$/.test(label) ? label.replace(/0+$/, "").replace(/\.$/, "") : label;
  }
  function pct(value) {
    if (value == null || !isFinite(value)) return "n/a";
    if (value === 0) return "0%";
    const p = value * 100;
    return (p >= 10 ? p.toFixed(0) : p >= 1 ? p.toFixed(1) : p >= 0.01 ? p.toFixed(2) : p.toExponential(0)) + "%";
  }
  function niceTicks(low, high, count) {
    const span = high - low || 1;
    const raw = span / count;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
    const ticks = [];
    for (let v = Math.ceil(low / step - 1e-9) * step; v <= high + step * 1e-6; v += step) ticks.push(+v.toPrecision(12));
    return ticks;
  }
  function logTicks(low, high) {
    const ticks = [];
    for (let e = Math.ceil(Math.log10(low) - 1e-9); e <= Math.floor(Math.log10(high) + 1e-9); e++) ticks.push(Math.pow(10, e));
    if (ticks.length < 3) {
      const more = [];
      for (let e = Math.floor(Math.log10(low)); e <= Math.ceil(Math.log10(high)); e++)
        for (const m of [1, 2, 5]) { const v = m * Math.pow(10, e); if (v >= low * 0.999 && v <= high * 1.001) more.push(v); }
      return more;
    }
    return ticks;
  }
  function scale(low, high, a, b, log) {
    if (log) { const l = Math.log(low), h = Math.log(high); return (v) => a + ((Math.log(Math.max(v, low * 1e-6)) - l) / (h - l)) * (b - a); }
    return (v) => a + ((v - low) / (high - low || 1)) * (b - a);
  }
  function tooltip(root) {
    const tip = document.createElement("div");
    tip.className = "tip";
    tip.hidden = true;
    root.appendChild(tip);
    return {
      show(html, x, y) {
        tip.innerHTML = html;
        tip.hidden = false;
        const box = root.getBoundingClientRect();
        const w = tip.offsetWidth;
        let left = x - box.left + 12;
        if (left + w > box.width) left = Math.max(0, x - box.left - w - 12);
        tip.style.left = left + "px";
        tip.style.top = Math.max(0, y - box.top - tip.offsetHeight - 8) + "px";
      },
      hide() { tip.hidden = true; },
    };
  }
  function frame(root, spec, height) {
    root.innerHTML = "";
    if (spec.title) { const h = document.createElement("div"); h.className = "chart-title"; h.textContent = spec.title; root.appendChild(h); }
    if (spec.subtitle) { const h = document.createElement("div"); h.className = "chart-sub"; h.textContent = spec.subtitle; root.appendChild(h); }
    const width = Math.max(320, Math.min(root.clientWidth || 720, 860));
    const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, width: "100%", role: "img", "aria-label": spec.title || "chart" });
    root.appendChild(svg);
    return { svg, width, height };
  }
  function legend(root, names) {
    if (names.length < 2) return;
    const box = document.createElement("div");
    box.className = "legend";
    names.forEach((name, i) => {
      const item = document.createElement("span");
      item.innerHTML = `<i style="background:${SERIES[i]}"></i>${name}`;
      box.appendChild(item);
    });
    root.insertBefore(box, root.querySelector("svg"));
  }
  function axes(svg, m, width, height, x, y, xt, yt, spec, xfmt, yfmt) {
    yt.forEach((v) => {
      el("line", { x1: m.l, x2: width - m.r, y1: y(v), y2: y(v), class: "grid" }, svg);
      text(svg, m.l - 6, y(v) + 4, trim(yfmt(v)), { class: "tick", "text-anchor": "end" });
    });
    el("line", { x1: m.l, x2: width - m.r, y1: height - m.b, y2: height - m.b, class: "axis" }, svg);
    xt.forEach((v) => {
      el("line", { x1: x(v), x2: x(v), y1: height - m.b, y2: height - m.b + 4, class: "axis" }, svg);
      text(svg, x(v), height - m.b + 16, trim(xfmt(v)), { class: "tick", "text-anchor": "middle" });
    });
    if (spec.xLabel) text(svg, (m.l + width - m.r) / 2, height - 4, spec.xLabel, { class: "label", "text-anchor": "middle" });
    if (spec.yLabel) text(svg, m.l - 44, m.t - 8, spec.yLabel, { class: "label" });
  }
  function markers(svg, list, x, m, height) {
    (list || []).forEach((mark, i) => {
      const px = x(mark.x);
      if (!(px >= m.l - 1 && px <= 2000)) return;
      el("line", { x1: px, x2: px, y1: m.t, y2: height - m.b, class: "marker" }, svg);
      text(svg, px + (mark.left ? -4 : 4), m.t + 10 + 12 * (mark.row || 0), mark.label, { class: "marker-label", "text-anchor": mark.left ? "end" : "start" });
    });
  }

  /* Histogram: one series as bars, two series as step lines. y is the share of the total. */
  function hist(root, spec) {
    const series = spec.series.map((s) => Object.assign({}, s, { data: get(s.path) }));
    const { svg, width, height } = frame(root, spec, spec.height || 250);
    legend(root, series.map((s) => s.name));
    const m = { l: 52, r: 14, t: 22, b: 40 };
    const edges = series[0].data.edges;
    const log = spec.log != null ? spec.log : !!series[0].data.log;
    const lo = spec.xMin != null ? spec.xMin : edges[0], hi = spec.xMax != null ? spec.xMax : edges[edges.length - 1];
    const shares = series.map((s) => {
      const total = s.data.total != null ? s.data.total : s.data.counts.reduce((a, b) => a + b, 0) + (s.data.below || 0) + (s.data.above || 0);
      return s.data.counts.map((c) => c / total);
    });
    let top = 0;
    shares.forEach((sh) => sh.forEach((v, i) => { if (edges[i + 1] > lo && edges[i] < hi) top = Math.max(top, v); }));
    const yt = niceTicks(0, top, 4);
    const ymax = Math.max(top, yt[yt.length - 1]);
    const x = scale(lo, hi, m.l, width - m.r, log), y = scale(0, ymax, height - m.b, m.t, false);
    const xt = log ? logTicks(lo, hi) : niceTicks(lo, hi, 6);
    const scaleX = spec.xScale || 1;
    axes(svg, m, width, height, x, y, xt, yt, spec, (v) => fmt(v * scaleX), pct);
    const clip = (v) => Math.min(Math.max(v, m.l), width - m.r);
    if (series.length === 1) {
      shares[0].forEach((v, i) => {
        if (edges[i + 1] <= lo || edges[i] >= hi || v === 0) return;
        const x0 = clip(x(edges[i])), x1 = clip(x(edges[i + 1]));
        el("rect", { x: x0 + 0.5, y: y(v), width: Math.max(x1 - x0 - 1, 0.5), height: height - m.b - y(v), fill: SERIES[0] }, svg);
      });
    } else {
      shares.forEach((sh, k) => {
        let d = "";
        sh.forEach((v, i) => {
          if (edges[i + 1] <= lo || edges[i] >= hi) return;
          const x0 = clip(x(edges[i])), x1 = clip(x(edges[i + 1]));
          d += (d ? "L" : "M") + x0.toFixed(1) + " " + y(v).toFixed(1) + "L" + x1.toFixed(1) + " " + y(v).toFixed(1);
        });
        el("path", { d, fill: "none", stroke: SERIES[k], "stroke-width": 2, "stroke-linejoin": "round" }, svg);
      });
    }
    markers(svg, spec.markers, x, m, height);
    const tip = tooltip(root);
    const cursor = el("line", { y1: m.t, y2: height - m.b, class: "cursor", visibility: "hidden" }, svg);
    const hit = el("rect", { x: m.l, y: m.t, width: width - m.l - m.r, height: height - m.t - m.b, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (event) => {
      const box = svg.getBoundingClientRect();
      const px = ((event.clientX - box.left) / box.width) * width;
      let index = -1;
      for (let i = 0; i < edges.length - 1; i++) if (px >= x(edges[i]) && px < x(edges[i + 1])) index = i;
      if (index < 0) return tip.hide();
      const mid = (x(edges[index]) + x(edges[index + 1])) / 2;
      cursor.setAttribute("x1", mid); cursor.setAttribute("x2", mid); cursor.setAttribute("visibility", "visible");
      const unit = spec.unit || "";
      let html = `<b>${fmt(edges[index] * scaleX)} to ${fmt(edges[index + 1] * scaleX)} ${unit}</b>`;
      series.forEach((s, k) => { html += `<div><i style="background:${SERIES[k]}"></i>${s.name || "share"}: ${pct(shares[k][index])}</div>`; });
      tip.show(html, event.clientX, event.clientY);
    });
    hit.addEventListener("mouseleave", () => { tip.hide(); cursor.setAttribute("visibility", "hidden"); });
  }

  /* Horizontal bars for categories. rows: [{label, value, note}] or a path to an object {label: value}. */
  function bars(root, spec) {
    let rows = spec.rows;
    if (!rows) {
      const data = get(spec.path);
      rows = Array.isArray(data)
        ? data.map((d) => ({ label: d[spec.labelKey], value: d[spec.valueKey] }))
        : Object.keys(data).map((k) => ({ label: (spec.labelPrefix || "") + k + (spec.labelSuffix || ""), value: data[k] }));
    }
    rows = rows.filter((r) => r.value != null);
    const rowH = 26;
    const labelW = spec.labelWidth || 150;
    const { svg, width, height } = frame(root, spec, rows.length * rowH + 34);
    const m = { l: labelW, r: 64, t: 6, b: 28 };
    const total = rows.reduce((a, r) => a + r.value, 0);
    const top = Math.max(...rows.map((r) => r.value));
    const xt = niceTicks(0, top, 4);
    const x = scale(0, Math.max(top, xt[xt.length - 1]), m.l, width - m.r, false);
    const show = spec.share ? (v) => pct(v / total) : spec.percent ? pct : (v) => fmt(v * (spec.valueScale || 1), spec.unit);
    xt.forEach((v) => {
      el("line", { x1: x(v), x2: x(v), y1: m.t, y2: height - m.b, class: "grid" }, svg);
      text(svg, x(v), height - m.b + 15, spec.percent ? pct(v) : trim(fmt(v * (spec.valueScale || 1))), { class: "tick", "text-anchor": "middle" });
    });
    el("line", { x1: m.l, x2: m.l, y1: m.t, y2: height - m.b, class: "axis" }, svg);
    const tip = tooltip(root);
    rows.forEach((r, i) => {
      const cy = m.t + i * rowH + rowH / 2;
      text(svg, m.l - 8, cy + 4, r.label, { class: "tick cat", "text-anchor": "end" });
      const w = Math.max(x(r.value) - m.l, 1);
      const bar = el("path", { d: `M${m.l} ${cy - 8}h${Math.max(w - 4, 0)}a4 4 0 0 1 4 4v8a4 4 0 0 1 -4 4h${-Math.max(w - 4, 0)}z`, fill: SERIES[0] }, svg);
      text(svg, m.l + w + 6, cy + 4, show(r.value), { class: "value" });
      const target = el("rect", { x: 0, y: cy - rowH / 2, width, height: rowH, fill: "transparent" }, svg);
      target.addEventListener("mousemove", (event) => {
        bar.setAttribute("opacity", 0.75);
        tip.show(`<b>${r.label}</b><div>${spec.valueName || "value"}: ${show(r.value)}${spec.share ? " (" + fmt(r.value) + ")" : ""}</div>${r.note ? "<div>" + r.note + "</div>" : ""}`, event.clientX, event.clientY);
      });
      target.addEventListener("mouseleave", () => { bar.setAttribute("opacity", 1); tip.hide(); });
    });
    if (spec.xLabel) text(svg, (m.l + width - m.r) / 2, height - 2, spec.xLabel, { class: "label", "text-anchor": "middle" });
  }

  /* Median line with the band between two quantiles, against the step index. */
  function band(root, spec) {
    const rows = get(spec.path);
    const { svg, width, height } = frame(root, spec, spec.height || 240);
    const m = { l: 52, r: 16, t: 22, b: 40 };
    const k = spec.scale || 1;
    const xs = rows.map((r) => r.frame + 1);
    const hiKey = spec.hiKey || "p75", loKey = spec.loKey || "p25";
    const lo = spec.yMin != null ? spec.yMin : Math.min(...rows.map((r) => r[loKey] * k));
    const hi = spec.yMax != null ? spec.yMax : Math.max(...rows.map((r) => r[hiKey] * k));
    const yt = niceTicks(lo, hi, 4);
    const x = scale(1, Math.max(...xs), m.l, width - m.r, !!spec.logX), y = scale(Math.min(lo, yt[0]), Math.max(hi, yt[yt.length - 1]), height - m.b, m.t, false);
    const xt = spec.logX ? [1, 2, 4, 8, 16, 32, 64, 128].filter((v) => v <= Math.max(...xs)) : niceTicks(1, Math.max(...xs), 6);
    const yfmt = spec.percent ? pct : (v) => fmt(v);
    axes(svg, m, width, height, x, y, xt, yt, spec, (v) => String(v), yfmt);
    const cy = (v) => Math.min(Math.max(y(v), m.t), height - m.b);
    let area = "";
    rows.forEach((r, i) => { area += (i ? "L" : "M") + x(xs[i]).toFixed(1) + " " + cy(r[hiKey] * k).toFixed(1); });
    for (let i = rows.length - 1; i >= 0; i--) area += "L" + x(xs[i]).toFixed(1) + " " + cy(rows[i][loKey] * k).toFixed(1);
    el("path", { d: area + "Z", fill: SERIES[0], opacity: 0.14 }, svg);
    let line = "";
    rows.forEach((r, i) => { line += (i ? "L" : "M") + x(xs[i]).toFixed(1) + " " + cy(r.p50 * k).toFixed(1); });
    el("path", { d: line, fill: "none", stroke: SERIES[0], "stroke-width": 2, "stroke-linejoin": "round" }, svg);
    if (spec.reference != null) {
      el("line", { x1: m.l, x2: width - m.r, y1: y(spec.reference), y2: y(spec.reference), class: "marker" }, svg);
      text(svg, width - m.r - 4, y(spec.reference) - 5, spec.referenceLabel || "", { class: "marker-label", "text-anchor": "end" });
    }
    const tip = tooltip(root);
    const cursor = el("line", { y1: m.t, y2: height - m.b, class: "cursor", visibility: "hidden" }, svg);
    const dot = el("circle", { r: 4, fill: SERIES[0], stroke: "var(--surface)", "stroke-width": 2, visibility: "hidden" }, svg);
    const hit = el("rect", { x: m.l, y: m.t, width: width - m.l - m.r, height: height - m.t - m.b, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (event) => {
      const box = svg.getBoundingClientRect();
      const px = ((event.clientX - box.left) / box.width) * width;
      let best = 0;
      xs.forEach((v, i) => { if (Math.abs(x(v) - px) < Math.abs(x(xs[best]) - px)) best = i; });
      const r = rows[best];
      cursor.setAttribute("x1", x(xs[best])); cursor.setAttribute("x2", x(xs[best])); cursor.setAttribute("visibility", "visible");
      dot.setAttribute("cx", x(xs[best])); dot.setAttribute("cy", cy(r.p50 * k)); dot.setAttribute("visibility", "visible");
      tip.show(`<b>step ${xs[best]} of the episode</b><div>median: ${yfmt(r.p50 * k)}</div><div>${loKey} to ${hiKey}: ${yfmt(r[loKey] * k)} to ${yfmt(r[hiKey] * k)}</div><div>physical steps measured: ${r.n}</div>`, event.clientX, event.clientY);
    });
    hit.addEventListener("mouseleave", () => { tip.hide(); cursor.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); });
  }

  /* Rows of points on a log axis against a shaded band (the training range). */
  function range(root, spec) {
    const rows = spec.rows;
    const rowH = 24;
    const { svg, width, height } = frame(root, spec, rows.length * rowH + 62);
    const m = { l: spec.labelWidth || 230, r: 70, t: 24, b: 38 };
    const x = scale(spec.xMin, spec.xMax, m.l, width - m.r, true);
    const xt = logTicks(spec.xMin, spec.xMax);
    xt.forEach((v) => {
      el("line", { x1: x(v), x2: x(v), y1: m.t, y2: height - m.b, class: "grid" }, svg);
      text(svg, x(v), height - m.b + 15, trim(fmt(v)), { class: "tick", "text-anchor": "middle" });
    });
    (spec.bands || []).forEach((b) => {
      el("rect", { x: x(b.low), y: m.t, width: x(b.high) - x(b.low), height: height - m.t - m.b, fill: SERIES[0], opacity: b.opacity || 0.12 }, svg);
      text(svg, (x(b.low) + x(b.high)) / 2, m.t - 7, b.label, { class: "marker-label", "text-anchor": "middle" });
    });
    const tip = tooltip(root);
    rows.forEach((r, i) => {
      const cy = m.t + i * rowH + rowH / 2;
      text(svg, m.l - 10, cy + 4, r.label, { class: "tick cat", "text-anchor": "end" });
      const inside = r.value >= spec.inLow && r.value <= spec.inHigh;
      const px = Math.min(Math.max(x(r.value), m.l), width - m.r);
      const dot = el("circle", { cx: px, cy, r: 5, fill: inside ? SERIES[0] : SERIES[1], stroke: "var(--surface)", "stroke-width": 2 }, svg);
      text(svg, px + 9, cy + 4, fmt(r.value), { class: "value" });
      const target = el("rect", { x: 0, y: cy - rowH / 2, width, height: rowH, fill: "transparent" }, svg);
      target.addEventListener("mousemove", (event) => {
        dot.setAttribute("r", 6.5);
        tip.show(`<b>${r.label}</b><div>S = ${fmt(r.value)} (${inside ? "inside" : "outside"} the sampled range)</div>${r.note ? "<div>" + r.note + "</div>" : ""}`, event.clientX, event.clientY);
      });
      target.addEventListener("mouseleave", () => { dot.setAttribute("r", 5); tip.hide(); });
    });
    el("line", { x1: m.l, x2: width - m.r, y1: height - m.b, y2: height - m.b, class: "axis" }, svg);
    if (spec.xLabel) text(svg, (m.l + width - m.r) / 2, height - 4, spec.xLabel, { class: "label", "text-anchor": "middle" });
    const box = document.createElement("div");
    box.className = "legend";
    box.innerHTML = `<span><i style="background:${SERIES[0]}"></i>inside the sampled training range</span><span><i style="background:${SERIES[1]}"></i>outside it</span>`;
    root.insertBefore(box, svg);
  }

  const KINDS = { hist, bars, band, range };
  function draw() {
    document.querySelectorAll(".chart[data-spec]").forEach((root) => {
      try {
        const spec = JSON.parse(root.getAttribute("data-spec"));
        KINDS[spec.type](root, spec);
      } catch (error) {
        root.textContent = "Chart could not be drawn: " + error.message;
      }
    });
  }
  let timer = null;
  window.addEventListener("resize", () => { clearTimeout(timer); timer = setTimeout(draw, 150); });
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", draw); else draw();
})();
