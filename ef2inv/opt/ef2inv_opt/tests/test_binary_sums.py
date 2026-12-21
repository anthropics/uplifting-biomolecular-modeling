"""Test that bundled binaries are checked against SHA256SUMS before loading.

Needs no GPU or toolchain.
"""

import hashlib
import importlib.util
import json
import os
import shutil

import pytest

from opt_core import gates

from ._paths import KDIR, OPT

BINARY_SUFFIXES = (".so", ".cubin", ".xz", ".ptx", ".fatbin")
SHIPPED = os.path.join(KDIR, "ef2_t16", "sm_90a")
CUBIN = "ef2_transition_cute.cubin"
SUMS = "SHA256SUMS"


def _sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _binaries(root):
    out = []
    for r, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        out += [os.path.join(r, f) for f in sorted(files) if f.endswith(BINARY_SUFFIXES)]
    return out


def _nvjit(kdir):
    spec = importlib.util.spec_from_file_location("ef2_t16_nvjit_under_test", os.path.join(kdir, "ef2_t16_nvjit.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture()
def fresh(monkeypatch):
    """Reset the module-level state in `gates` for this test."""
    monkeypatch.setattr(gates, "_BINARY_VERDICTS", {})
    monkeypatch.setattr(gates, "_SUMS_READ", {})
    monkeypatch.setattr(gates, "BINARIES_HELD", [])
    return gates


def _carried_copy(tmp_path, monkeypatch):
    """Import a copy of the nvjit loader and its cubins under tmp_path."""
    k = tmp_path / "k"
    k.mkdir()
    shutil.copy2(os.path.join(KDIR, "ef2_t16_nvjit.py"), str(k / "ef2_t16_nvjit.py"))
    shutil.copytree(os.path.join(KDIR, "ef2_t16"), str(k / "ef2_t16"))
    m = _nvjit(str(k))
    ent = m.shipped_manifest()["cubins"]["ef2_transition_cute"]
    monkeypatch.setattr(m, "source_key", lambda src, options: ent["source_key"])
    return m, ent, os.path.join(str(k), "ef2_t16", "sm_90a")


def test_every_carried_binary_is_a_sha256sums_line_with_its_digest(fresh):
    bins = _binaries(OPT)
    assert [os.path.relpath(b, OPT).replace(os.sep, "/") for b in bins] == [
        "forward/design_speedups/k/ef2_t16/sm_90a/" + CUBIN
    ]
    for b in bins:
        sums = os.path.join(os.path.dirname(b), SUMS)
        assert os.path.isfile(sums), sums
        assert gates.read_sums(sums).get(os.path.basename(b)) == _sha(b), b
        assert gates.binary_refusal(b) is None
    assert gates.BINARIES_HELD == [(os.path.abspath(b), _sha(b)[:16]) for b in bins]
    with open(os.path.join(SHIPPED, "manifest.json"), encoding="utf-8") as fh:
        man = json.load(fh)
    assert gates.read_sums(os.path.join(SHIPPED, SUMS)) == {CUBIN: man["cubins"]["ef2_transition_cute"]["cubin_sha256"]}


def test_the_carried_cubin_is_served_through_its_sha256sums_line(tmp_path, monkeypatch, capsys, fresh):
    m, ent, d = _carried_copy(tmp_path, monkeypatch)
    cub = m.shipped_cubin("", "ef2_transition_cute.cu", verbose=False)
    assert cub.source == "shipped" and cub.sha256 == ent["cubin_sha256"] == _sha(os.path.join(d, CUBIN))
    assert gates.BINARIES_HELD == [(os.path.join(d, CUBIN), ent["cubin_sha256"][:16])]
    assert SUMS not in capsys.readouterr().err


@pytest.mark.parametrize("fault", ["zeroed", "unlisted", "altered"])
def test_a_cubin_off_its_sha256sums_line_is_refused_by_name_before_any_load(
    tmp_path, monkeypatch, capsys, fresh, fault
):
    m, ent, d = _carried_copy(tmp_path, monkeypatch)
    sums, cubin = os.path.join(d, SUMS), os.path.join(d, CUBIN)
    good = _sha(cubin)
    if fault == "zeroed":
        with open(sums, "w", encoding="utf-8") as fh:
            fh.write("0" * 64 + "  " + CUBIN + "\n")
        reason = f"sha256 {good[:16]} != {sums} {'0' * 16}"
    elif fault == "unlisted":
        with open(sums, "w", encoding="utf-8") as fh:
            fh.write(good + "  another.cubin\n")
        reason = f"not listed in {sums}"
    else:
        with open(cubin, "ab") as fh:
            fh.write(b"\0")
        reason = f"sha256 {_sha(cubin)[:16]} != {sums} {good[:16]}"
    n_rec = len(m.records())
    with pytest.raises(m.NvjitUnavailable) as ei:
        m.shipped_cubin("", "ef2_transition_cute.cu", verbose=False)
    assert str(cubin) in str(ei.value) and reason in str(ei.value)
    assert [ln for ln in capsys.readouterr().err.splitlines() if SUMS in ln] == [
        f"[opt_core] {SUMS}: not loading {cubin}: {reason}"
    ]
    assert gates.BINARIES_HELD == [] and len(m.records()) == n_rec
