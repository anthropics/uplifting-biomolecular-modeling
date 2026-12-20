#!/usr/bin/env python3
"""Check that the installed fair-esm matches the version and commit pinned in PINS.json.

Every esm/**.py file in the pinned archive must match its installed copy by sha256.

Usage:
    python -I stock/check_pins.py
"""

import hashlib
import json
import os
import sys
import tarfile
from importlib import metadata

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(HERE)
DIST = "fair-esm"


def read_pins():
    with open(os.path.join(HERE, "PINS.json"), encoding="utf-8") as fh:
        return json.load(fh)


def archive_files(archive_path):
    """Return {member: sha256} for each esm/**.py file in the pinned archive."""
    out = {}
    with tarfile.open(archive_path, "r:gz") as tar:
        for m in tar.getmembers():
            if m.isfile() and m.name.startswith("esm/") and m.name.endswith(".py"):
                out[m.name] = hashlib.sha256(tar.extractfile(m).read()).hexdigest()
    return out


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(pin, archive_path, dist):
    """Compare an installed distribution with the pin and return (problems, detail)."""
    bad = []
    base = str(dist.locate_file(""))
    detail = {"version": dist.version, "location": base, "files_checked": 0, "files_absent": [], "files_differ": []}
    if dist.version != pin["version"]:
        bad.append(
            f"found {DIST} {dist.version} in {base}, but expected {DIST} {pin['version']} (commit "
            f"{pin['commit'][:8]}). To install it, run: pip install --no-deps {archive_path}"
        )
    if not os.path.isfile(archive_path):
        bad.append(f"cannot check {DIST} because its source archive is missing: {archive_path}")
        return bad, detail
    want = archive_files(archive_path)
    if not want:
        bad.append(f"cannot check {DIST} because {archive_path} contains no esm/*.py files")
    for rel, digest in sorted(want.items()):
        detail["files_checked"] += 1
        p = os.path.join(base, rel)
        if not os.path.isfile(p):
            detail["files_absent"].append(rel)
        elif _sha(p) != digest:
            detail["files_differ"].append(rel)
    if detail["files_absent"]:
        bad.append(
            f"{len(detail['files_absent'])} {DIST} file(s) are missing from {base}, including "
            f"{', '.join(detail['files_absent'][:3])}. To restore them, reinstall from {pin['archive']}."
        )
    if detail["files_differ"]:
        bad.append(
            f"{len(detail['files_differ'])} {DIST} file(s) in {base} differ from {pin['archive']} (commit "
            f"{pin['commit'][:8]}), including {', '.join(detail['files_differ'][:3])}. To restore them, "
            "reinstall from that archive."
        )
    return bad, detail


def main(argv):
    if argv:
        print("usage: python -I stock/check_pins.py", file=sys.stderr)
        return 2
    pin = read_pins()["upstream"][DIST]
    archive_path = os.path.join(TREE, pin["archive"])
    try:
        dist = metadata.distribution(DIST)
    except metadata.PackageNotFoundError:
        print(
            f"check_pins: {DIST} is not installed in this Python environment ({sys.executable}). To install version "
            f"{pin['version']}, run: pip install --no-deps {archive_path}",
            file=sys.stderr,
        )
        return 3
    bad, d = check(pin, archive_path, dist)
    if bad:
        for b in bad:
            print(f"check_pins: {b}", file=sys.stderr)
        return 3
    print(
        f"{DIST} {d['version']} (commit {pin['commit'][:8]}) is installed in {d['location']}, and its "
        f"{d['files_checked']} Python files match {pin['archive']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
