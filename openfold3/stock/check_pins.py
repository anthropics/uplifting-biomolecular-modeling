#!/usr/bin/env python3
"""Check that the installed openfold3 matches the pinned wheel, file for file.

Without the pinned wheel, check the install against its own RECORD and the tagged source in
stock/src. Never imports openfold3.

Usage:
    python -I stock/check_pins.py [--quiet] [--wheel-vs-source] [--weights PATH] [--json PATH]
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
PREFIX = "[openfold3-opt]"
MODEL_CONFIG = "openfold3/projects/of3_all_atom/config/model_config.py"  # Its hash is printed in the summary line.
TEST_DATA_DIRS = ("test_data", "testdata")  # Upstream test data, which stock/src may omit.


def read_pins(path=None):
    with open(path or os.path.join(HERE, "PINS.json"), encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record_hashes(record_text):
    """Parse RECORD text into {path: sha256 hex} for openfold3/ files."""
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


def wheel_path(pins):
    return os.path.join(HERE, os.path.basename(pins["wheel"]["file"]))


def installed_record(dist):
    """Return {path: sha256 hex} for openfold3/ files in the installed distribution's RECORD."""
    out = {}
    for f in dist.files or []:
        name = str(f).replace(os.sep, "/")
        if (
            name.startswith("openfold3/")
            and "__pycache__" not in name
            and f.hash is not None
            and f.hash.mode == "sha256"
        ):
            out[name] = base64.urlsafe_b64decode(f.hash.value + "=" * (-len(f.hash.value) % 4)).hex()
    return out


def wheel_record(pins):
    path = wheel_path(pins)
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith(".dist-info/RECORD"))
        return path, record_hashes(z.read(name).decode())


def check_installed(pins):
    """Check the installed version and file hashes, and return (errors, details)."""
    bad, detail = (
        [],
        {
            "version": None,
            "reference": None,
            "files": 0,
            "ok": 0,
            "mismatch": [],
            "missing": [],
            "tag_files": 0,
            "tag_ok": 0,
            "tag_differ": [],
            "tag_test_data_absent": [],
            "tag_missing": [],
        },
    )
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
    have_wheel = os.path.isfile(wheel_path(pins))
    detail["reference"] = "wheel" if have_wheel else "record+tag"
    if have_wheel:
        _, want = wheel_record(pins)
    else:
        want = installed_record(dist)
        if not want:
            bad.append(
                f"stock/{os.path.basename(pins['wheel']['file'])} not found and the installed openfold3 has no RECORD "
                "checksums, so the installation cannot be verified"
            )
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
            f"{len(detail['mismatch'])} installed files differ from the "
            f"{'expected wheel' if have_wheel else 'install RECORD'}: "
            + "; ".join(f"{n} {g}!={w}" for n, g, w in detail["mismatch"][:3])
        )
    if not have_wheel and want:  # Without the wheel, check the install against the tagged source.
        src = os.path.join(HERE, "src")
        if not os.path.isdir(os.path.join(src, "openfold3")):
            bad.append(
                f"neither stock/{os.path.basename(pins['wheel']['file'])} nor stock/src/openfold3 found, so the "
                "installation cannot be verified"
            )
        else:
            for name, digest in sorted(want.items()):
                p = os.path.join(src, name)
                if not os.path.isfile(p):
                    detail[
                        "tag_test_data_absent"
                        if any(part in TEST_DATA_DIRS for part in name.split("/")[:-1])
                        else "tag_missing"
                    ].append(name)
                    continue
                detail["tag_files"] += 1
                if sha256_file(p) == digest:
                    detail["tag_ok"] += 1
                else:
                    detail["tag_differ"].append(name)
            if detail["tag_differ"]:
                bad.append(
                    f"{len(detail['tag_differ'])} installed files differ from the tagged source stock/src (tag "
                    f"{pins['upstream']['tag']}): {detail['tag_differ'][:3]}"
                )
            if detail["tag_missing"]:
                bad.append(
                    f"{len(detail['tag_missing'])} installed files have no counterpart in the tagged source stock/src "
                    f"(tag {pins['upstream']['tag']}): {detail['tag_missing'][:3]}"
                )
    return bad, detail


def check_wheel_vs_source(pins):
    """Check that each openfold3/ file in the pinned wheel matches stock/src."""
    bad, detail = [], {"wheel_sha256": None, "files": 0, "identical": 0, "differ": []}
    if not os.path.isfile(wheel_path(pins)):
        return [
            f"--wheel-vs-source requires stock/{os.path.basename(pins['wheel']['file'])}, which was not found"
        ], detail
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
    # Also accept the equivalent checkpoint downloaded by upstream's setup_openfold.
    if got == pins["weights"]["registry_sha256"]:
        want = got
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
    if detail.get("reference") == "record+tag":
        line = (
            f"{PREFIX} pins: openfold3 {detail.get('version')} installed==RECORD {detail['ok']}/{detail['files']} "
            f"files ==tag {pins['upstream']['tag']} {pins['upstream']['commit'][:8]} "
            f"{detail['tag_ok']}/{detail['tag_files']} source files ({len(detail['tag_test_data_absent'])} openfold3 "
            "test-data files not in this checkout) (model_config.py "
            f"{(detail.get('model_config_sha256') or '-')[:8]}); wheel not found (install with: "
            f"{pins['upstream'].get('install') or 'pip install openfold3==' + pins['openfold3_version']})"
        )
    else:
        line = (
            f"{PREFIX} pins: openfold3 {detail.get('version')} installed==wheel {detail['ok']}/{detail['files']} files "
            f"(model_config.py {(detail.get('model_config_sha256') or '-')[:8]})"
        )
    if a.wheel_vs_source:
        bad2, d2 = check_wheel_vs_source(pins)
        bad += bad2
        out["wheel_vs_source"] = d2
        line += (
            (
                f"; wheel {d2['wheel_sha256'][:8]} == tag {pins['upstream']['tag']} {pins['upstream']['commit'][:8]}: "
                f"{d2['identical']}/{d2['files']} files"
            )
            if d2.get("wheel_sha256")
            else "; --wheel-vs-source: wheel not found"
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
