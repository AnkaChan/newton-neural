# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test installation integrity and recovery without downloading the dataset."""

import hashlib
import json
import zipfile

import numpy as np
import prepare_data
import pytest


def test_window_bit_patterns():
    rng = np.random.default_rng(42)
    bits = rng.integers(0, 2**32, size=(27, 18056, 3), dtype="<u4")
    expected = bytes(128) + bits.tobytes()
    bits[1:] = bits[1:] - bits[:-1]
    packed = bytes(128) + bits.view(np.uint8).transpose(2, 0, 1).tobytes()
    assert prepare_data.decode_window(packed) == expected


def test_atomic_install(tmp_path, monkeypatch):
    folder = tmp_path / "datasets"
    source = tmp_path / "cache.zip"
    payload = b"example"
    manifest = json.dumps({"files": {"faces.npy": hashlib.sha256(payload).hexdigest()}}).encode()
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("manifest.json", manifest)
        archive.writestr("faces.npy", payload)
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_data.install(str(source), folder)
    assert not list(folder.iterdir())
    monkeypatch.setattr(prepare_data, "ARCHIVE_SHA256", hashlib.sha256(source.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="manifest"):
        prepare_data.install(str(source), folder)
    assert not list(folder.iterdir())
    monkeypatch.setattr(prepare_data, "MANIFEST_SHA256", hashlib.sha256(manifest).hexdigest())
    cache, count = prepare_data.install(str(source), folder)
    assert count == 2 and (cache / "faces.npy").read_bytes() == payload
    source.unlink()
    assert prepare_data.install(str(source), folder) == (cache, count)
    (cache / "faces.npy").write_bytes(b"damaged")
    with pytest.raises(ValueError, match=r"faces\.npy"):
        prepare_data.install(str(source), folder)
    assert (cache / "faces.npy").read_bytes() == b"damaged"
