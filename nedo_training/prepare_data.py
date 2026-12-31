# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Install the frozen SOMA v3 cache without the offline body generator or a GPU."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ARCHIVE = "https://ankachen.com/artifacts/nedo-soma-v3/nedo-soma-v3.zip"
ARCHIVE_SHA256 = "58b1c915da6428a90eb393f17f995d9525e62ed54ef4a4f5d05f3cb66c50bccc"
MANIFEST_SHA256 = "e19fbb837bdc0e228b79c8c98f60e877b035c6f131ab99d68bd2de7691a15009"


def check_digest(stream, expected, name):
    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")


def verify(cache):
    """Check all assets against a pinned manifest, including on repeated installation."""
    manifest = cache / "manifest.json"
    with manifest.open("rb") as stream:
        check_digest(stream, MANIFEST_SHA256, manifest.name)
    files = json.loads(manifest.read_bytes())["files"]
    for name, digest in files.items():
        with (cache / name).open("rb") as stream:
            check_digest(stream, digest, name)
    return len(files) + 1


def decode_window(data):
    """Reverse integer differences of float32 bit patterns without rounding."""
    # The archive keeps the original NPY header, then 12 byte planes for each XYZ triple.
    planes = np.frombuffer(data, dtype=np.uint8, offset=128).reshape(12, 27, 18056)
    delta = np.ascontiguousarray(planes.transpose(1, 2, 0)).view("<u4")
    return data[:128] + np.cumsum(delta, axis=0, dtype="<u4").astype("<u4", copy=False).tobytes()


def unpack(archive, folder):
    with archive.open("rb") as stream:
        check_digest(stream, ARCHIVE_SHA256, "SOMA archive")
        stream.seek(0)
        with zipfile.ZipFile(stream) as bundle:
            manifest = bundle.read("manifest.json")
            if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
                raise ValueError("Unexpected SOMA manifest")
            (folder / "manifest.json").write_bytes(manifest)
            for name in json.loads(manifest)["files"]:
                if Path(name).name != name or name in (".", ".."):
                    raise ValueError("Invalid asset name")
                if name.startswith("clip_"):
                    data = decode_window(bundle.read(name + ".delta"))
                else:
                    data = bundle.read(name)
                (folder / name).write_bytes(data)


def install(source, parent):
    """Stage on the destination filesystem. Preserve existing caches even if verification fails."""
    cache = parent / "nedo-soma-v3"
    if cache.exists():
        return cache, verify(cache)
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix="nedo-soma-v3-") as work:
        staging = Path(work) / "dataset"
        staging.mkdir()
        archive = Path(work) / "cache.zip"
        if source.startswith("https://"):
            request = urllib.request.Request(source, headers={"User-Agent": "NeDO-SOMA/3.0"})
            with urllib.request.urlopen(request, timeout=120) as remote, archive.open("xb") as local:
                shutil.copyfileobj(remote, local, length=8 * 1024**2)
        else:
            path = Path(source).expanduser()
            if not path.is_file():
                raise FileNotFoundError("SOMA archive unavailable. Check --source or use the default public release.")
            # Spool the mounted archive once. Range reads from an object-store mount are expensive.
            shutil.copyfile(path, archive)
        unpack(archive, staging)
        count = verify(staging)
        staging.rename(cache)
    return cache, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=os.environ.get("NEDO_SOMA_ARCHIVE", ARCHIVE), help="Path or HTTPS URL")
    parser.add_argument(
        "--datasets",
        type=Path,
        default=os.environ.get("NEDO_DATASETS") or Path(__file__).resolve().parents[1] / "datasets",
    )
    args = parser.parse_args()
    try:
        path, count = install(args.source, args.datasets.expanduser().resolve())
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Could not install SOMA v3. {exc}\n")
    print(f"Verified {count} files in {path}")  # noqa: T201


if __name__ == "__main__":
    main()
