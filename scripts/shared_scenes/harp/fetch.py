# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Mirror a specific HARP demo publication privately, validating every source file against its Git blob ID."""

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path
from urllib.parse import quote

REPO = "harp-dexterity/harp-dexterity.github.io"
REV = "41bc03e543fa0682be6f08609fd160d178120ffd"


def retrieve(url):
    return subprocess.check_output(["curl", "-fsSL", "--retry", "2", "--max-time", "120", url])


def blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def inventory(base):
    manifest = base / "tree.json"
    if not manifest.exists():
        manifest.write_bytes(retrieve(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1"))
    tree = json.loads(manifest.read_bytes())
    if tree["sha"] != REV or tree["truncated"]:
        raise ValueError("Wrong or truncated HARP tree")
    files = [f for f in tree["tree"] if f["type"] == "blob"]
    for entry in files:
        p = Path(entry["path"])
        if p.is_absolute() or ".." in p.parts or entry["mode"] not in ("100644", "100755"):
            raise ValueError(p)
    return sorted(files, key=lambda x: (not x["path"].startswith("live/"), x["path"].endswith(".mp4"), x["path"]))


def collect(base, workers, verify):
    base.mkdir(exist_ok=True, parents=True)
    entries = inventory(base)

    def get(row):
        name = row["path"]
        dest = base / "upstream" / name
        if dest.exists() and blob(dest.read_bytes()) == row["sha"]:
            return
        if dest.exists() or verify:
            raise ValueError(f"Missing or modified {name}")
        path = quote(name)
        for url in (
            f"https://raw.githubusercontent.com/{REPO}/{REV}/{path}",
            f"https://harp-dexterity.github.io/{path}",
        ):
            try:
                content = retrieve(url)
            except subprocess.CalledProcessError:
                continue
            if len(content) == row["size"] and blob(content) == row["sha"]:
                dest.parent.mkdir(exist_ok=True, parents=True)
                tmp = dest.with_name(dest.name + ".part")
                tmp.write_bytes(content)
                tmp.replace(dest)
                return
        raise RuntimeError(name)

    failed = []
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(get, entry): entry for entry in entries}
        for i, j in enumerate(concurrent.futures.as_completed(jobs), 1):
            try:
                j.result()
            except Exception as e:
                failed.append(str(e))
                print("FAILED", jobs[j]["path"], e, flush=True)
            if i % 100 == 0:
                print("Checked", i, len(entries), flush=True)
    if failed:
        raise RuntimeError(failed)
    print("Verified", len(entries), "files", sum(e["size"] for e in entries), "bytes", REV)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    collect(args.base, args.workers, args.verify)
