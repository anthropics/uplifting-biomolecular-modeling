#!/usr/bin/env python3
"""Check that the installed opendde is byte-identical to the pinned wheel.

usage: python -I stock/check_pins.py [--quiet] [--json]

Each package file in the wheel's RECORD is hashed where it is installed. Uses only the standard library.
"""

import base64
import hashlib
import importlib.metadata as md
import json
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))


def pins():
    with open(os.path.join(HERE, "PINS.json")) as fh:
        return json.load(fh)


def wheel_record(path):
    """Return {path: sha256 hex} for the wheel's package files, from its RECORD."""
    with zipfile.ZipFile(path) as z:
        rec = [n for n in z.namelist() if n.endswith(".dist-info/RECORD")][0]
        out = {}
        for line in z.read(rec).decode().splitlines():
            if not line.strip():
                continue
            name, digest, _size = line.rsplit(",", 2)
            if name.endswith(".dist-info/RECORD") or ".dist-info/" in name or not digest.startswith("sha256="):
                continue
            out[name] = base64.urlsafe_b64decode(digest[len("sha256=") :] + "==").hex()
        return out


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(quiet=False):
    p = pins()
    want_v = p["upstream"]["version"]
    wheel = os.path.join(HERE, os.path.basename(p["wheel"]["file"]))
    if not os.path.isfile(wheel):
        return 3, f"{wheel} not found (see the wheel entry in stock/PINS.json)", {}
    try:
        dist = md.distribution("opendde")
    except md.PackageNotFoundError:
        return (
            3,
            (
                f"opendde is not installed (expected version {want_v} from {p['wheel']['file']}). If you installed it "
                "with 'pip install --user' or put it on PYTHONPATH, use a virtual environment instead."
            ),
            {},
        )
    have_v = dist.version
    detail = {"version": have_v, "pinned_version": want_v, "route": None, "files": 0, "mismatch": [], "missing": []}
    du = dist.read_text("direct_url.json")
    if du:
        d = json.loads(du)
        detail["route"] = d.get("url") + (
            " (directory)" if "dir_info" in d else " (vcs)" if "vcs_info" in d else " (archive)"
        )
    else:
        detail["route"] = "index (no direct_url.json)"
    if have_v != want_v:
        return 3, f"opendde {have_v} is installed, expected {want_v} ({p['wheel']['file']})", detail
    want = wheel_record(wheel)
    detail["files"] = len(want)
    for name, sha in want.items():
        loc = dist.locate_file(name)
        if not os.path.isfile(loc):
            detail["missing"].append(name)
        elif sha256_file(loc) != sha:
            detail["mismatch"].append(name)
    # Reject extra .py files that the wheel's RECORD doesn't list.
    extra = []
    for pkg in ("opendde", "runner"):
        root = dist.locate_file(pkg)
        if os.path.isdir(root):
            for dp, dn, fn in os.walk(root):
                dn[:] = [x for x in dn if x != "__pycache__"]
                for f in fn:
                    if f.endswith(".py"):
                        rel = os.path.relpath(os.path.join(dp, f), os.path.dirname(str(root))).replace(os.sep, "/")
                        if rel not in want:
                            extra.append(rel)
    detail["extra"] = extra
    if detail["missing"] or detail["mismatch"] or extra:
        return (
            3,
            (
                f"opendde {have_v} is installed ({detail['route']}) but its files do not match the required wheel: "
                f"{len(detail['mismatch'])} differ, {len(detail['missing'])} missing, {len(extra)} extra, for example "
                f"{(detail['mismatch'] + detail['missing'] + extra)[:3]}"
            ),
            detail,
        )
    if not quiet:
        print(
            f"opendde {have_v} matches the required version {want_v}. {len(want)}/{len(want)} package files match the "
            f"required wheel. Install source: {detail['route']}"
        )
    return 0, None, detail


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    rc, msg, detail = check(quiet="--quiet" in argv)
    if msg:
        print(f"[opendde-opt stock] {msg}", file=sys.stderr)
    if "--json" in argv:
        print(json.dumps({"rc": rc, "message": msg, **detail}, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
