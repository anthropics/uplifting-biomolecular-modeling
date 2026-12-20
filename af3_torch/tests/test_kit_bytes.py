"""Check the kit's bundled files against the upstream archive and the declared changes."""

import json
import os
import tarfile

import pytest

HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPT = os.path.join(HOME, "opt")
STOCK = os.path.join(HOME, "stock")
PINS = json.load(open(os.path.join(STOCK, "PINS.json"), encoding="utf-8"))
KIT_XFOLD = os.path.join(OPT, "forward", "af3t", "af3_torch", "xfold")
CARRIED = {"forward/af3t": 41, "forward/dtk": 2}  # Expected file count for each bundled directory.


def _present():
    out = []
    for d, _, fs in os.walk(os.path.join(OPT, "forward")):
        out += [os.path.relpath(os.path.join(d, f), OPT) for f in fs if f != "README.md"]
    return sorted(out)


def test_total_accounting():
    present = _present()
    assert len(present) == sum(CARRIED.values()) == 43
    for d, n in CARRIED.items():
        assert sum(1 for rel in present if rel.startswith(d + "/")) == n, d


def test_no_bytecode_or_caches_in_the_carried_dirs():
    stray = [rel for rel in _present() if "__pycache__" in rel or rel.endswith((".pyc", ".pyo"))]
    assert not stray, stray


def test_declared_patches_match_the_tree():
    K = PINS["kit_patches"]
    rel = K["root"].rstrip("/").split("/", 1)[1]
    assert rel in CARRIED, K["root"]
    present = [p[len(rel) + 1 :] for p in _present() if p.startswith(rel + "/")]
    touched = set()
    for patch in K["patches"]:
        assert patch["file"].startswith("patches/") and os.path.isfile(os.path.join(HOME, "stock", patch["file"])), (
            patch["id"]
        )
        assert patch["what"] and patch["applies"] and patch["id"] and patch["reason"], patch["id"]
        for path in patch["touches"]:
            assert path not in touched and path in present, (rel, path)
            touched.add(path)


def _patches():
    K = PINS["kit_patches"]
    return [(os.path.join(HOME, K["root"]), p) for p in K["patches"]]


def _patched_xfold_files():
    out = set()
    for root, p in _patches():
        for path in p["touches"]:
            full = os.path.normpath(os.path.join(root, path))
            if full.startswith(KIT_XFOLD + os.sep):
                out.add("xfold/" + os.path.relpath(full, KIT_XFOLD))
    return out


def test_patch_diffs_exist_and_are_declared():
    for _, p in _patches():
        assert p["file"].startswith("patches/") and os.path.isfile(os.path.join(STOCK, p["file"])), p["file"]


def _archive_package():
    with tarfile.open(os.path.join(STOCK, PINS["upstream"]["archive"]["file"]), "r:gz") as t:
        prefix = f"xfold-{PINS['upstream']['commit']}/xfold/"
        return {
            m.name[len(prefix) :]: t.extractfile(m).read()
            for m in t.getmembers()
            if m.isfile() and m.name.startswith(prefix)
        }


def test_kit_xfold_is_the_archive_plus_the_port():
    if not os.path.isfile(os.path.join(STOCK, PINS["upstream"]["archive"]["file"])):
        pytest.skip(
            f"stock/{PINS['upstream']['archive']['file']} is not in this tree (run.sh install fetches it: "
            "stock/fetch_upstream.py)"
        )
    up = _archive_package()
    kit = {}
    for d, dns, fs in os.walk(KIT_XFOLD):
        dns[:] = [x for x in dns if x != "__pycache__"]
        for f in fs:
            if not f.endswith(".pyc"):
                p = os.path.join(d, f)
                kit[os.path.relpath(p, KIT_XFOLD)] = open(p, "rb").read()
    changed = sorted(f"xfold/{k}" for k in up if k in kit and up[k] != kit[k])
    added = sorted(f"xfold/{k}" for k in kit if k not in up)
    removed = sorted(f"xfold/{k}" for k in up if k not in kit)
    port = PINS["upstream"]["port"]
    patched = _patched_xfold_files()
    assert not patched & set(port["changed_files"])
    assert changed == sorted(set(port["changed_files"]) | patched), changed
    assert added == sorted(port["added_files"]), added
    assert removed == [], removed
    same = [k for k in up if k in kit and up[k] == kit[k]]
    assert len(same) == len(up) - len(changed)


def test_hardware_cells_are_the_kit_files():
    cells = PINS["hardware"]["kernel_cells"]
    assert set(cells) == set()
    for name, c in cells.items():
        tab = json.load(open(os.path.join(HOME, c["file"]), encoding="utf-8"))
        assert sorted(k for k in tab if not k.startswith("_")) == sorted(c["keys"]), name
