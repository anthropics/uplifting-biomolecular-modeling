# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
import gzip
import io
import os

import numpy as np
import pytest

from shell_fold import build, groups


@pytest.mark.parametrize("link", [os.symlink, os.link])
def test_nothing_is_written_through_a_link(link, tmp_path, monkeypatch):
    chains = np.random.default_rng(0).normal([10, 20, 40], 5, (40, 4, 3)) @ groups.rotations("T")[:, None]
    monkeypatch.setattr(build, "read", lambda *_: [("A" * 40, chains)])
    monkeypatch.setattr(build.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(gzip.compress(b"")))
    monkeypatch.setattr(build, "__file__", str(tmp_path / "build.py"))
    (tmp_path / "library.tsv").write_text("0XXX 1 T 1")
    (tmp_path / "mine").touch()
    (folder := tmp_path / "library").mkdir()
    link(tmp_path / "mine", folder / "0XXX.npz")
    os.symlink(tmp_path / "absent", folder / "0XXX.cif.gz")
    build.main(folder)
    assert not (tmp_path / "mine").read_bytes() and not (tmp_path / "absent").exists()
    assert np.load(folder / "0XXX.npz")["group"] == "T"
