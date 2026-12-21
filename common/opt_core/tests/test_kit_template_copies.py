"""Check that each kit's `_build_backend.py` and `_core_gate.py` match the kit template byte for byte."""

import glob
import os

import pytest

CORE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASE_DIR = os.path.dirname(os.path.dirname(CORE_DIR))  # Repository root.
TEMPLATE_DIR = os.path.join(CORE_DIR, "kit_template")
TEMPLATE_NAMES = ("_build_backend.py", "_core_gate.py")


def _kit_copies():
    out = []
    for name in TEMPLATE_NAMES:
        out += [(name, p) for p in glob.glob(os.path.join(RELEASE_DIR, "*", "opt", "**", name), recursive=True)]
    return sorted(out, key=lambda t: t[1])


_COPIES = _kit_copies()

if not _COPIES:

    def test_kit_copies_present():
        pytest.skip(
            "no sibling kit opt/ directories checked out beside common/ (e.g. an sdist-only install of opt_core alone)"
        )
else:

    @pytest.mark.parametrize("name,path", _COPIES, ids=[os.path.relpath(p, RELEASE_DIR) for _, p in _COPIES])
    def test_kit_copy_matches_template(name, path):
        with open(os.path.join(TEMPLATE_DIR, name), "rb") as fh:
            want = fh.read()
        with open(path, "rb") as fh:
            got = fh.read()
        assert got == want, f"{path} has drifted from kit_template/{name}"
