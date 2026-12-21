#!/usr/bin/env python3
"""Check that the installed boltzgen's version and .py files match the pinned wheel.

A different torch build triggers a warning, not an error. This script uses only the standard
library, so it can run before the kit is imported.

    python -I stock/check_pins.py [--quiet]
"""

import base64
import hashlib
import importlib.metadata as md
import json
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = "boltzgen"


def read_pins(path=None):
    with open(path or os.path.join(HERE, "PINS.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def wheel_record(wheel_path):
    """Return {path: sha256 hex} for the package's files listed in the wheel's RECORD."""
    out = {}
    with zipfile.ZipFile(wheel_path) as z:
        rec = next(n for n in z.namelist() if n.endswith(".dist-info/RECORD"))
        for line in z.read(rec).decode().splitlines():
            parts = line.split(",")
            if len(parts) < 2 or not parts[1].startswith("sha256=") or not parts[0].startswith(PACKAGE + "/"):
                continue
            b64 = parts[1][len("sha256=") :]
            out[parts[0]] = base64.urlsafe_b64decode(b64 + "=" * (-len(b64) % 4)).hex()
    return out


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def torch_build():
    """Return the installed torch version without importing torch, or None."""
    try:
        dist = md.distribution("torch")
    except md.PackageNotFoundError:
        return None
    version = dist.version
    try:
        src = dist.locate_file("torch/version.py").read_text(encoding="utf-8")
    except (OSError, AttributeError, ValueError):
        return version
    m = re.search(r"^__version__\b[^=\n]*=\s*['\"]([^'\"]+)['\"]", src, re.M)
    full = m.group(1) if m else None
    if full and "+" not in version and full.split("+")[0] == version:
        version = full
    if "+" not in version:
        m = re.search(r"^cuda\b[^=\n]*=\s*['\"]([^'\"]*)['\"]", src, re.M)
        cuda = (m.group(1) or None) if m else None
        version = f"{version}+cu{cuda.replace('.', '')}" if cuda else f"{version} (CUDA build unknown)"
    return version


def stack_record(pins):
    want = str(pins["stack_of_record"]["torch"])
    found = torch_build()
    pinned = found is not None and found == want
    line = (
        None
        if pinned
        else f"STACK mismatch: {'torch ' + found if found else 'torch not installed'} (expected torch {want})"
    )
    return {"torch": found, "pinned_torch": want, "pinned": pinned, "line": line}


def check(pins=None, wheel_path=None):
    """Return (errors, detail), where no errors means boltzgen matches the pins."""
    pins = pins or read_pins()
    want = pins["boltzgen_version"]
    wheel_path = wheel_path or os.path.join(HERE, os.path.basename(pins["wheel"]["file"]))
    detail = {"python": sys.version.split()[0], "stack": stack_record(pins)}
    try:
        dist = md.distribution(PACKAGE)
    except md.PackageNotFoundError:
        detail[PACKAGE] = None
        return [
            (
                f"{PACKAGE} is not installed, expected {PACKAGE}=={want} (pip install --no-deps "
                f"{pins['wheel']['file']}). If you installed it with 'pip install --user' or put it on PYTHONPATH, "
                "use a virtual environment instead"
            )
        ], detail
    bad = []
    d = {
        "version": dist.version,
        "location": str(dist.locate_file("")),
        "pinned": False,
        "files_checked": 0,
        "files_differ": [],
    }
    if dist.version != want:
        bad.append(f"{PACKAGE} {dist.version} is installed, expected version {want}")
    if os.path.isfile(wheel_path):
        base = dist.locate_file("")
        differ = []
        for rel, digest in wheel_record(wheel_path).items():
            if not rel.endswith(".py"):
                continue
            p = os.path.join(str(base), rel)
            d["files_checked"] += 1
            if not os.path.isfile(p) or _sha(p) != digest:
                differ.append(rel)
        d["files_differ"] = differ
        if differ:
            bad.append(
                f"{PACKAGE} {dist.version} at {base}: {len(differ)} file(s) differ from the "
                f"expected wheel ({differ[:3]}...)"
            )
        if d["files_checked"] == 0:
            bad.append(f"the expected wheel {wheel_path} contains no {PACKAGE} .py files")
    else:
        bad.append(f"wheel not found: {wheel_path} (set in stock/PINS.json wheel.file)")
    d["pinned"] = not bad
    detail[PACKAGE] = d
    return bad, detail


def main():
    quiet = "--quiet" in sys.argv[1:]
    bad, detail = check(read_pins())
    s = detail["stack"]
    if not quiet:
        b = detail.get(PACKAGE) or {}
        if b.get("pinned"):
            print(
                f"{PACKAGE} {b['version']} at {b['location']}: required version found "
                f"({b['files_checked']} files match the wheel)"
            )
        print(
            f"torch {s['torch'] or 'not installed'}: {'matches' if s['pinned'] else 'differs from'} the tested "
            f"version ({s['pinned_torch']}). Python {detail['python']}"
        )
    if s["line"]:
        print(f"{s['line']}. Continuing anyway.", file=sys.stderr)
    if bad:
        for line in bad:
            print(f"check_pins: {line}", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
