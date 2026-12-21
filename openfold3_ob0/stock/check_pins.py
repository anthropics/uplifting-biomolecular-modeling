#!/usr/bin/env python3
"""Check that the installed openfold3 matches the pinned wheel, file by file.

Usage:
    python -I stock/check_pins.py [--quiet] [--wheel-vs-source] [--weights PATH] [--json PATH]

Exits with status 3 if any check fails. Never imports openfold3.
"""

import argparse
import base64
import hashlib
import importlib.metadata as md
import json
import os
import runpy
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PREFIX = "[openfold3_ob0-opt]"
MODEL_CONFIG = "openfold3/projects/of3_all_atom/config/model_config.py"


def read_pins(path=None):
    with open(path or os.path.join(HERE, "PINS.json"), encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(path):  # Defined here so that this script works without opt_core installed.
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record_hashes(record_text):
    """Map RECORD lines under openfold3/ to {path: sha256 hex}."""
    out = {}
    for line in record_text.splitlines():
        if not line or not line.startswith("openfold3/"):
            continue
        name, digest, _size = line.rsplit(",", 2)
        if not digest.startswith("sha256="):
            continue
        b64 = digest[len("sha256=") :]
        out[name] = base64.urlsafe_b64decode(b64 + "=" * (-len(b64) % 4)).hex()
    return out


def wheel_record(pins):
    path = os.path.join(HERE, os.path.basename(pins["wheel"]["file"]))
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith(".dist-info/RECORD"))
        return path, record_hashes(z.read(name).decode())


def check_installed(pins):
    """Check installed files against the pinned wheel's RECORD and return (bad, detail)."""
    bad, detail = [], {"version": None, "files": 0, "ok": 0, "mismatch": [], "missing": []}
    try:
        dist = md.distribution("openfold3")
    except md.PackageNotFoundError:
        return [
            (
                f"openfold3 is not installed (expected version {pins['openfold3_version']}). If you installed it with "
                "'pip install --user' or put it on PYTHONPATH, use a virtual environment instead"
            )
        ], detail
    detail["version"] = dist.version
    if dist.version != pins["openfold3_version"]:
        bad.append(f"openfold3 {dist.version} is installed, expected {pins['openfold3_version']}")
    _, want = wheel_record(pins)
    detail["files"] = len(want)
    root = dist.locate_file("")
    for name, digest in sorted(want.items()):
        p = os.path.join(str(root), name)
        if not os.path.isfile(p):
            detail["missing"].append(name)
            continue
        got = sha256_file(p)
        if got == digest:
            detail["ok"] += 1
        else:
            detail["mismatch"].append((name, got[:8], digest[:8]))
    detail["model_config_sha256"] = (
        sha256_file(os.path.join(str(root), MODEL_CONFIG))
        if os.path.isfile(os.path.join(str(root), MODEL_CONFIG))
        else None
    )
    detail["model_config_pinned_sha256"] = want.get(MODEL_CONFIG)
    if detail["missing"]:
        bad.append(f"{len(detail['missing'])} wheel files missing from the install: {detail['missing'][:3]}")
    if detail["mismatch"]:
        bad.append(
            f"{len(detail['mismatch'])} installed files differ from the expected wheel: "
            + "; ".join(f"{n} {g}!={w}" for n, g, w in detail["mismatch"][:3])
        )
    return bad, detail


def check_wheel_vs_source(pins):
    """Check the wheel's packaged files against stock/src and return (bad, detail)."""
    bad, detail = [], {"wheel_sha256": None, "files": 0, "identical": 0, "differ": []}
    path, want = wheel_record(pins)
    detail["wheel_sha256"] = sha256_file(path)
    src = os.path.join(HERE, "src")
    detail["files"] = len(want)
    for name, digest in sorted(want.items()):
        p = os.path.join(src, name)
        if os.path.isfile(p) and sha256_file(p) == digest:
            detail["identical"] += 1
        else:
            detail["differ"].append(name)
    if detail["differ"]:
        bad.append(
            f"{len(detail['differ'])} wheel files not byte-identical to stock/src (tag "
            f"{pins['upstream']['tag']}): {detail['differ'][:3]}"
        )
    return bad, detail


def check_weights(pins, path):
    """Check a checkpoint's sha256 against PINS.json."""
    name, want = pins["weights"]["file"], pins["weights"]["sha256"]
    if not os.path.isfile(path):
        return [f"weights {path}: no such file"], {
            "path": path,
            "exists": False,
            "pinned_file": name,
            "pinned_sha256": want,
        }
    if runpy.run_path(os.path.realpath(__file__ + "/../../../common/opt_core/opt_core/weights_folder.py"))[
        "can_change"
    ](path):
        return [
            (
                f"weights {path}: the path contains a symbolic link, so a run could read a different file. Replace "
                "the link with a copy of the file."
            )
        ], {"path": path, "exists": True, "pinned_file": name, "pinned_sha256": want}
    got = sha256_file(path)
    bad = [] if got == want else [f"weights {path} have sha256 {got[:8]}, expected {want[:8]} ({name})"]
    return bad, {
        "path": path,
        "exists": True,
        "sha256": got,
        "pinned_file": name,
        "pinned_sha256": want,
        "is_pinned": got == want,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument(
        "--wheel-vs-source",
        action="store_true",
        help="Also check every packaged openfold3/ file against the tagged source in stock/src.",
    )
    ap.add_argument(
        "--weights",
        default=None,
        help="Also check the sha256 of this checkpoint against the expected weights in stock/PINS.json.",
    )
    ap.add_argument("--json", default=None, help="Write the check results as JSON to this path.")
    a = ap.parse_args(argv)
    pins = read_pins()
    bad, detail = check_installed(pins)
    out = {"installed": detail}
    line = (
        f"{PREFIX} pins: openfold3 {detail.get('version')} installed==wheel {detail['ok']}/{detail['files']} files "
        f"(model_config.py {(detail.get('model_config_sha256') or '-')[:8]})"
    )
    if a.wheel_vs_source:
        bad2, d2 = check_wheel_vs_source(pins)
        bad += bad2
        out["wheel_vs_source"] = d2
        line += (
            f"; wheel {d2['wheel_sha256'][:8]} == tag {pins['upstream']['tag']} {pins['upstream']['commit'][:8]}: "
            f"{d2['identical']}/{d2['files']} files"
        )
    if a.weights:
        bad4, d4 = check_weights(pins, a.weights)
        bad += bad4
        out["weights"] = d4
        line += (
            f"; weights {(d4.get('sha256') or '-')[:8]} {'==' if d4.get('is_pinned') else '!='} {d4['pinned_file']} "
            f"{d4['pinned_sha256'][:8]}"
        )
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
    if not a.quiet:
        print(line, file=sys.stderr, flush=True)
    for b in bad:
        print(f"{PREFIX} NOT STOCK: {b}", file=sys.stderr, flush=True)
    return 3 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
