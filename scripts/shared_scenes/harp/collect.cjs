// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0

// Serve the pinned demo to a local browser. Only the scheduling loop and recording hooks differ.
const http = require("node:http"),
  fs = require("node:fs"),
  path = require("node:path");
const { chromium } = require(process.env.PW || "playwright");
const root = path.resolve(process.argv[2]),
  src = path.join(root, "upstream/live/sim");
const options = {
  surface: ["worker.mjs", "surface-u13800", 600, 57],
  shared: ["worker.mjs", "sharedtask-u5400", 600, 57],
  fmb9: ["worker_fmb9.mjs", "fmb9-u4000", 6000, 32],
  furn4: ["worker_furn.mjs", "furn4_antistall_u2000", 6000, 64],
};
const jobs = Number(process.env.WORKERS || 8);
const extract = process.env.ASSEMBLE;
const rerun = process.argv[3];
const out = rerun
  ? fs.mkdtempSync(path.join(root, "rerun-"))
  : path.join(root, extract ? "assembly" : "records");
if (rerun) console.log("Independent capture", out);
function replace(s, pattern, sub) {
  const t = s.replace(pattern, sub);
  if (t === s) throw Error("upstream source changed: " + pattern);
  return t;
}
function inject(name, text) {
  if (name !== "worker_furn.mjs") {
    text = replace(
      text,
      "mj.mj_step(model, data);",
      "self.beforeStep(model,data,S); mj.mj_step(model, data); self.afterStep(data);",
    );
  }
  if (name === "js/furn_sim.mjs") return text;
  if (name === "worker.mjs")
    text = replace(
      text,
      /if \(!new URL\(import.meta.url\).searchParams.has\("offline"\)\) \{[\s\S]*$/,
      "",
    );
  else {
    text = replace(text, /^boot\(\).+$/m, "");
    text = replace(text, /^  loop\(\);/m, "");
  }
  return (
    text + "\n" + fs.readFileSync(path.join(__dirname, "observer.js"), "utf8")
  );
}
const server = http.createServer((req, res) => {
  try {
    const url = new URL(req.url, "http://127.0.0.1");
    const name = decodeURIComponent(url.pathname.slice(1));
    if (
      req.headers.host !== server.origin ||
      (req.headers.origin && req.headers.origin !== "http://" + server.origin)
    )
      throw Error("invalid origin");
    if (req.method === "POST") {
      if (!/^save\/(surface|shared|fmb9|furn4)\/\d+\.(json|bin)$/.test(name))
        throw Error("bad name");
      const dest = path.join(out, name.slice(5)),
        tmp = dest + ".tmp";
      const sink = fs.createWriteStream(tmp);
      sink.on("finish", () => {
        fs.renameSync(tmp, dest);
        res.end("ok");
      });
      req.pipe(sink);
      return;
    }
    if (!name || name === "favicon.ico") {
      res.setHeader("Content-Type", "text/html");
      res.end("<title>Local HARP recorder</title>");
      return;
    }
    if (name === "assemble.mjs") {
      res.setHeader("Content-Type", "application/javascript");
      res.end(fs.readFileSync(path.join(__dirname, name)));
      return;
    }
    if (/^read\/(surface|shared|fmb9|furn4)\/\d+\.(json|bin)$/.test(name)) {
      fs.createReadStream(path.join(root, "records", name.slice(5))).pipe(res);
      return;
    }
    const file = path.resolve(src, name);
    if (!file.startsWith(src + path.sep) || !fs.existsSync(file)) {
      console.error("404", name);
      res.writeHead(404);
      res.end();
      return;
    }
    res.setHeader(
      "Content-Type",
      name.endsWith(".wasm")
        ? "application/wasm"
        : name.endsWith("js")
          ? "application/javascript"
          : "application/octet-stream",
    );
    if (name.startsWith("worker") || name === "js/furn_sim.mjs")
      res.end(inject(name, fs.readFileSync(file, "utf8")));
    else fs.createReadStream(file).pipe(res);
  } catch (e) {
    console.error(e.message);
    res.writeHead(400);
    res.end();
  }
});
async function main() {
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  server.origin = "127.0.0.1:" + server.address().port;
  const browser = await chromium.launch({
    executablePath: process.env.CHROME,
    args: ["--disable-dev-shm-usage"],
  });
  try {
    const page = await browser.newPage();
    page.on("console", (m) => {
      if (["log", "error"].includes(m.type()))
        console.log(m.text().slice(0, 320));
    });
    await page.goto("http://" + server.origin);
    const queue = [];
    for (const [name, [worker, policy, cap, count]] of Object.entries(
      options,
    )) {
      const dir = path.join(out, name);
      fs.mkdirSync(dir, { recursive: true });
      const ids = Array.from({ length: count }, (_, i) => i).filter(
        (i) =>
          (!rerun || rerun === name + "/" + i) &&
          (!extract ||
            fs.existsSync(path.join(root, "records", name, i + ".json"))) &&
          !fs.existsSync(path.join(dir, i + ".json")),
      );
      while (ids.length)
        queue.push(
          (extract ? "assemble.mjs" : worker) +
            "?" +
            new URLSearchParams({
              name,
              policy,
              limit: cap,
              ids: ids.splice(0, 3).join(","),
            }),
        );
    }
    if (rerun && !queue.length) throw Error("unknown episode " + rerun);
    await page.evaluate(
      async ({ jobs, queue }) => {
        async function next() {
          while (queue.length)
            await new Promise((resolve, reject) => {
              const url = queue.shift(),
                w = new Worker(url, { type: "module" });
              w.onerror = (e) =>
                reject(
                  Error(
                    url + " " + e.message + " " + e.filename + ":" + e.lineno,
                  ),
                );
              w.onmessage = ({ data: m }) => {
                if (m.type === "error") reject(Error(m.message));
                if (m.type === "finished") {
                  w.terminate();
                  resolve();
                }
                if (m.type === "saved") console.log(JSON.stringify(m));
              };
            });
        }
        await Promise.all(Array.from({ length: jobs }, next));
      },
      { jobs, queue },
    );
    if (rerun) {
      for (const suffix of [".bin", ".json"]) {
        const original = fs.readFileSync(
          path.join(root, "records", rerun + suffix),
        );
        const repeat = fs.readFileSync(path.join(out, rerun + suffix));
        if (!original.equals(repeat))
          throw Error("capture differs: " + rerun + suffix);
      }
      console.log("Identical states and metadata", rerun);
    }
  } finally {
    await browser.close();
  }
}
main()
  .catch((e) => {
    console.error(e);
    process.exitCode = 1;
  })
  .finally(() => server.close());
